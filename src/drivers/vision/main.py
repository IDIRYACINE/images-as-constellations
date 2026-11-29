#!/usr/bin/env python3

import yaml
import os
import time
import json
import logging
import random as _random
from contextlib import suppress
from datetime import datetime
import numpy as np

import torch
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as NativeDDP
from loss_functions.weighted_asymm import WeightedAsymmetricLossSingleLabel

from timm.data import create_dataset, create_loader, resolve_data_config, Mixup, FastCollateMixup, AugMixDataset
from timm.models import create_model, safe_model_name, resume_checkpoint, load_checkpoint
from timm.utils import *
from timm.optim import create_optimizer_v2, optimizer_kwargs
from timm.scheduler import create_scheduler
from timm.utils import NativeScaler
from loss_functions.create_loss_function import create_loss_functions

from sampler.weighted_sampler import create_weighted_sampler
from data_aug.inmem_cache import InMemoryCache
from data_aug.augment import build_augment
from data_aug.wavelet import build_wavelet, compose, MappedLoader
from data_aug.imbalance_mix import ClassBalancedView, BatchMixer

from parser import config_parser, parser

from drivers.vision.train_one_epoch import train_one_epoch
from drivers.vision.validate import validate


def _lock_owner_alive(lock_path):
    try:
        with open(lock_path) as f:
            pid = int(f.read().strip())
    except (OSError, ValueError):
        return True
    if os.name == 'nt':
        import ctypes
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        code = ctypes.c_ulong()
        ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        kernel32.CloseHandle(handle)
        return bool(ok) and code.value == 259
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


try:
    from torch.cuda.amp import autocast, GradScaler
    from torch.nn.parallel import DistributedDataParallel as ApexDDP
    from torch.nn import SyncBatchNorm

    has_apex = True
except ImportError:
    has_apex = False

has_native_amp = False
try:
    if getattr(torch.cuda.amp, 'autocast') is not None:
        has_native_amp = True
except AttributeError:
    pass

try:
    import wandb
    has_wandb = True
except ImportError:
    has_wandb = False

torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = False

_logger = logging.getLogger('train')


def convert_syncbn_model(model):
    return SyncBatchNorm.convert_sync_batchnorm(model)


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    _random.seed(worker_seed)


def _parse_args():
    args_config, remaining = config_parser.parse_known_args()
    if args_config.config:
        with open(args_config.config, 'r') as f:
            cfg = yaml.safe_load(f)
            parser.set_defaults(**cfg)

    args = parser.parse_args(remaining)

    args_text = yaml.safe_dump(args.__dict__, default_flow_style=False)
    return args, args_text


def _final_eval(model, args, data_config, loss_fn, amp_autocast, exp_name, best_path, loader_val):
    load_checkpoint(model, best_path)
    for split in [x.strip() for x in args.final_eval.split(',') if x.strip()]:
        if split == args.val_split:
            loader = loader_val
        else:
            ds = create_dataset(args.dataset, root=args.data_dir, split=split,
                                is_training=False, batch_size=args.batch_size)
            loader = create_loader(
                ds, input_size=data_config['input_size'],
                batch_size=args.validation_batch_size_multiplier * args.batch_size,
                is_training=False, use_prefetcher=args.prefetcher,
                interpolation=data_config['interpolation'], mean=data_config['mean'], std=data_config['std'],
                num_workers=args.workers if args.val_workers is None else args.val_workers,
                distributed=args.distributed, crop_pct=data_config['crop_pct'], pin_memory=args.pin_mem)
            wavelet = build_wavelet(args, data_config)
            if wavelet is not None:
                loader = MappedLoader(loader, wavelet)
        metrics, y_true, y_pred, y_prob = validate(
            model, loader, loss_fn, args, amp_autocast=amp_autocast,
            is_multi_class=args.num_classes > 2, return_probs=True, log_suffix=f' ({split})')
        _p = y_prob[:, 1] if y_prob.ndim == 2 and y_prob.shape[1] == 2 else y_prob
        dump = {'y_true': json.dumps(y_true.tolist()), 'y_pred': json.dumps(y_pred.tolist()),
                'y_prob': json.dumps(_p.astype(float).tolist())}
        out = get_outdir(args.output if args.output else './output/train', f'{exp_name}_{split}')
        with open(os.path.join(out, 'args.yaml'), 'w') as f:
            f.write(yaml.safe_dump(args.__dict__, default_flow_style=False))
        for name, payload in (('summary.csv', metrics), ('confusion_matrix.csv', dump)):
            path = os.path.join(out, name)
            update_summary(args.final_eval_epoch, {}, payload, path, write_header=not os.path.exists(path))
        _logger.info(f'final eval on {split}: ' + ', '.join(f'{k} {v:.4f}' for k, v in metrics.items()))


def main():
    setup_default_logging()
    args, args_text = _parse_args()

    if args.log_wandb:
        if has_wandb:
            wandb.init(project=args.experiment, config=args)
        else:
            _logger.warning("You've requested to log metrics to wandb but package not found. "
                            "Metrics not being logged to wandb, try `pip install wandb`")

    args.prefetcher = not args.no_prefetcher
    args.distributed = False
    if 'WORLD_SIZE' in os.environ:
        args.distributed = int(os.environ['WORLD_SIZE']) > 1
    args.device = 'cuda:0'
    args.world_size = 1
    args.rank = 0
    if args.distributed:
        args.device = 'cuda:%d' % args.local_rank
        torch.cuda.set_device(args.local_rank)
        torch.distributed.init_process_group(backend='nccl', init_method='env://')
        args.world_size = torch.distributed.get_world_size()
        args.rank = torch.distributed.get_rank()
        _logger.info('Training in distributed mode with multiple processes, 1 GPU per process. Process %d, total %d.'
                     % (args.rank, args.world_size))
    else:
        _logger.info('Training with a single process on 1 GPUs.')
    assert args.rank >= 0

    use_amp = None
    if args.amp:
        if has_native_amp:
            args.native_amp = True
        elif has_apex:
            args.apex_amp = True
    if args.apex_amp and has_apex:
        use_amp = 'apex'
    elif args.native_amp and has_native_amp:
        use_amp = 'native'
    elif args.apex_amp or args.native_amp:
        _logger.warning("Neither APEX or native Torch AMP is available, using float32. "
                        "Install NVIDA apex or upgrade to PyTorch 1.6")

    seed = args.seed + args.rank
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    _random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    model = create_model(
        args.model,
        pretrained=args.pretrained,
        num_classes=args.num_classes,
        drop_rate=args.drop,
        drop_connect_rate=args.drop_connect,
        drop_path_rate=args.drop_path,
        drop_block_rate=args.drop_block,
        global_pool=args.gp,
        bn_tf=args.bn_tf,
        bn_momentum=args.bn_momentum,
        bn_eps=args.bn_eps,
        scriptable=args.torchscript,
        checkpoint_path=args.initial_checkpoint)
    if args.num_classes is None:
        assert hasattr(model, 'num_classes'), 'Model must have `num_classes` attr if not set on cmd line/config.'
        args.num_classes = model.num_classes

    if args.local_rank == 0:
        _logger.info(
            f'Model {safe_model_name(args.model)} created, param count:{sum([m.numel() for m in model.parameters()])}')

    data_config = resolve_data_config(vars(args), model=model, verbose=args.local_rank == 0)

    num_aug_splits = 0
    if args.aug_splits > 0:
        assert args.aug_splits > 1, 'A split of 1 makes no sense'
        num_aug_splits = args.aug_splits

    model.cuda()
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)

    if args.distributed and args.sync_bn:
        assert not args.split_bn
        if has_apex and use_amp != 'native':
            model = convert_syncbn_model(model)
        else:
            model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        if args.local_rank == 0:
            _logger.info(
                'Converted model to use Synchronized BatchNorm. WARNING: You may have issues if using '
                'zero initialized BN layers (enabled by default for ResNets) while sync-bn enabled.')

    if args.torchscript:
        assert not use_amp == 'apex', 'Cannot use APEX AMP with torchscripted model'
        assert not args.sync_bn, 'Cannot use SyncBatchNorm with torchscripted model'
        model = torch.jit.script(model)

    model_uncompiled = model
    if args.torchcompile:
        assert not args.torchscript, 'Cannot use torch.compile with a torchscripted model'
        model = torch.compile(model)
        if args.local_rank == 0:
            _logger.info('Model wrapped with torch.compile.')

    if args.freeze_features:
        for param in model.parameters():
            param.requires_grad = False
        for param in model.get_classifier().parameters():
            param.requires_grad = True

    if args.freeze_class:
        for param in model.get_classifier().parameters():
            param.requires_grad = False

    optimizer = create_optimizer_v2(model, **optimizer_kwargs(cfg=args),
                                    param_group_fn=getattr(model, "lr_param_groups", None))

    amp_autocast = suppress
    loss_scaler = None
    if use_amp == 'apex':
        loss_scaler = GradScaler()
        if args.local_rank == 0:
            _logger.info('Using NVIDIA APEX AMP. Training in mixed precision.')
    elif use_amp == 'native':
        _amp_dtype = torch.bfloat16 if args.amp_dtype == 'bfloat16' else torch.float16
        from functools import partial
        amp_autocast = partial(torch.cuda.amp.autocast, dtype=_amp_dtype)
        loss_scaler = None if _amp_dtype == torch.bfloat16 else NativeScaler()
        if args.local_rank == 0:
            _logger.info(f'Using native Torch AMP. Training in mixed precision ({args.amp_dtype}).')
    else:
        if args.local_rank == 0:
            _logger.info('AMP not enabled. Training in float32.')

    resume_epoch = None
    if args.resume:
        resume_epoch = resume_checkpoint(
            model_uncompiled, args.resume,
            optimizer=None if args.no_resume_opt else optimizer,
            loss_scaler=None if args.no_resume_opt else loss_scaler,
            log_info=args.local_rank == 0)

    model_ema = None
    if args.model_ema:
        model_ema = ModelEmaV2(
            model, decay=args.model_ema_decay, device='cpu' if args.model_ema_force_cpu else None)
        if args.resume:
            load_checkpoint(model_ema.module, args.resume, use_ema=True)

    if args.distributed:
        if has_apex and use_amp != 'native':
            if args.local_rank == 0:
                _logger.info("Using NVIDIA APEX DistributedDataParallel.")
            model = ApexDDP(model, delay_allreduce=True)
        else:
            if args.local_rank == 0:
                _logger.info("Using native Torch DistributedDataParallel.")
            model = NativeDDP(model, device_ids=[args.local_rank])

    lr_scheduler, num_epochs = create_scheduler(args, optimizer)
    start_epoch = 0
    if args.start_epoch is not None:
        start_epoch = args.start_epoch
    elif resume_epoch is not None:
        start_epoch = resume_epoch
    if lr_scheduler is not None and start_epoch > 0:
        lr_scheduler.step(start_epoch)

    if args.local_rank == 0:
        _logger.info('Scheduled epochs: {}'.format(num_epochs))

    dataset_train = create_dataset(
        args.dataset,
        root=args.data_dir, split=args.train_split, is_training=True,
        batch_size=args.batch_size, repeats=args.epoch_repeats,
    )
    dataset_eval = create_dataset(
        args.dataset, root=args.data_dir, split=args.val_split, is_training=False, batch_size=args.batch_size)
    try:
        train_labels = np.array([s[1] for s in dataset_train.reader.samples])
        class_counts = np.bincount(train_labels, minlength=args.num_classes or 0).tolist()
    except (AttributeError, TypeError, IndexError):
        train_labels, class_counts = None, None


    if getattr(args, 'cache_dataset', False):
        dataset_train = InMemoryCache(dataset_train)
        dataset_eval = InMemoryCache(dataset_eval)
        _t0 = time.time()
        _n_train, _n_eval = dataset_train.preload(), dataset_eval.preload()
        _logger.info(f'Preloaded {_n_train} train + {_n_eval} val images into RAM '
                     f'in {time.time() - _t0:.1f}s')
        if getattr(args, 'cache_tensors', False):
            dataset_train.request_tensor_cache()
            dataset_eval.request_tensor_cache()
    elif getattr(args, 'cache_tensors', False):
        _logger.warning('--cache-tensors needs --cache-dataset; ignored')
    dataset_train_base = dataset_train
    if args.class_balanced:
        dataset_train = ClassBalancedView(dataset_train, train_labels)
        _logger.info(f'class-balanced training batches (ClassBalancedView); train class counts {class_counts}')

    collate_fn = None
    mixup_fn = None
    mixup_active = args.mixup > 0 or args.cutmix > 0. or args.cutmix_minmax is not None
    assert not (mixup_active and args.mix_mode != 'none'), '--mix-mode and timm --mixup/--cutmix are exclusive'
    if mixup_active:
        mixup_args = dict(
            mixup_alpha=args.mixup, cutmix_alpha=args.cutmix, cutmix_minmax=args.cutmix_minmax,
            prob=args.mixup_prob, switch_prob=args.mixup_switch_prob, mode=args.mixup_mode,
            label_smoothing=args.smoothing, num_classes=args.num_classes)
        if args.prefetcher:
            assert not num_aug_splits
            collate_fn = FastCollateMixup(**mixup_args)
        else:
            mixup_fn = Mixup(**mixup_args)

    if num_aug_splits > 1:
        dataset_train = AugMixDataset(dataset_train, num_splits=num_aug_splits)

    loader_generator = torch.Generator()
    loader_generator.manual_seed(args.seed)

    sampler = None
    if args.sampler_weight_class:
        sampler = create_weighted_sampler(dataset_train, mode=args.sampler_mode)

    train_interpolation = args.train_interpolation
    if args.no_aug or not train_interpolation:
        train_interpolation = data_config['interpolation']

    _loader_kwargs = {}
    _sampler_needs_attach = False
    from inspect import signature
    if sampler is not None:
        try:
            if 'sampler' in signature(create_loader).parameters:
                _loader_kwargs['sampler'] = sampler
            else:
                _sampler_needs_attach = True
        except (ValueError, TypeError):
            _sampler_needs_attach = True

    _worker_init_preconstruct = False
    try:
        if 'worker_init_fn' in signature(create_loader).parameters:
            _loader_kwargs['worker_init_fn'] = seed_worker
            _worker_init_preconstruct = True
    except (ValueError, TypeError):
        pass

    train_aug = build_augment(args, data_config, train_interpolation, mixup_active=mixup_active,
                              num_aug_splits=num_aug_splits, logger=_logger)
    _logger.info(f'training augmentation: {train_aug}')
    wavelet = build_wavelet(args, data_config)
    train_batch_fn = compose(train_aug.batch_fn, wavelet)
    if wavelet is not None:
        _logger.info(f'input transform: {wavelet} -> {wavelet.out_channels()} channels')
    torch.manual_seed(args.seed + args.rank)
    loader_train = create_loader(
        dataset_train,
        input_size=data_config['input_size'],
        batch_size=args.batch_size,
        **train_aug.loader_kwargs(),
        is_training=True,
        use_prefetcher=args.prefetcher,
        **_loader_kwargs,
        num_aug_splits=num_aug_splits,
        num_workers=args.workers,
        distributed=args.distributed,
        collate_fn=collate_fn,
        pin_memory=args.pin_mem,
        use_multi_epochs_loader=args.use_multi_epochs_loader,
    )
    if start_epoch > 0 and getattr(train_aug.batch_fn, 'device', None) == 'gpu':
        _h, _w = data_config['input_size'][-2:]
        _skipped = start_epoch * len(loader_train)
        for _ in range(_skipped):
            train_aug.batch_fn.draw(args.batch_size, _h, _w)
        _logger.info(f'GPU augmentation generator fast-forwarded by {_skipped} batches '
                     f'({start_epoch} epochs x {len(loader_train)} batches) for --resume')

    batch_mix = None
    if args.mix_mode != 'none':
        partner = None
        if args.mix_mode == 'balanced':
            partner = create_loader(
                ClassBalancedView(dataset_train_base, train_labels),
                input_size=data_config['input_size'], batch_size=args.batch_size,
                **train_aug.loader_kwargs(), is_training=True, use_prefetcher=args.prefetcher,
                num_workers=args.workers, distributed=args.distributed, pin_memory=args.pin_mem,
                use_multi_epochs_loader=args.use_multi_epochs_loader)
        batch_mix = BatchMixer(args.mix_mode, args.num_classes, args.seed, alpha=args.mix_alpha,
                               class_counts=class_counts, partner_loader=partner, batch_aug=train_batch_fn)
        _logger.info(f'batch mixing: {batch_mix}; train class counts {class_counts}')

    if _sampler_needs_attach:
        _dl = getattr(loader_train, 'loader', loader_train)
        _dl.sampler = sampler
        if hasattr(_dl, 'batch_sampler') and _dl.batch_sampler is not None:
            _dl.batch_sampler.sampler = sampler

    if not _worker_init_preconstruct:
        if hasattr(loader_train, 'loader'):
            loader_train.loader.worker_init_fn = seed_worker
        elif hasattr(loader_train, 'worker_init_fn'):
            loader_train.worker_init_fn = seed_worker

    loader_eval = create_loader(
        dataset_eval,
        input_size=data_config['input_size'],
        batch_size=args.validation_batch_size_multiplier * args.batch_size,
        is_training=False,
        use_prefetcher=args.prefetcher,
        interpolation=data_config['interpolation'],
        mean=data_config['mean'],
        std=data_config['std'],
        num_workers=args.workers if args.val_workers is None else args.val_workers,
        distributed=args.distributed,
        crop_pct=data_config['crop_pct'],
        pin_memory=args.pin_mem,
    )
    if wavelet is not None:
        loader_eval = MappedLoader(loader_eval, wavelet)


    if getattr(args, 'cache_tensors', False) and getattr(args, 'cache_dataset', False):
        for _name, _ds in (('train', dataset_train), ('val', dataset_eval)):
            if _ds.tensor_cache_active:
                _logger.info(f'tensor cache ON for {_name}: {_ds.tensor_cache_reason}; PIL transform skipped (bit-identical)')
            else:
                _logger.warning(f'tensor cache NOT applied to {_name}: {_ds.tensor_cache_reason}; PIL path kept, results unchanged')

    train_loss_fn, validate_loss_fn = create_loss_functions(loss_name=args.loss_name,gamma_neg=args.gamma_neg, gamma_pos=args.gamma_pos,class_weights=args.class_weights,
                                                            class_counts=class_counts)


    eval_metric = args.eval_metric
    best_metric = None
    best_epoch = None
    saver = None
    output_dir = None
    if args.rank == 0:
        if args.experiment:
            exp_name = args.experiment
        else:
            exp_name = '-'.join([
                datetime.now().strftime("%Y%m%d-%H%M%S"),
                safe_model_name(args.model),
                str(data_config['input_size'][-1])
            ])
        output_dir = get_outdir(args.output if args.output else './output/train', exp_name)

        _lock_path = os.path.join(output_dir, '.run.lock')
        if start_epoch == 0:
            if os.path.exists(_lock_path) and not _lock_owner_alive(_lock_path):
                _logger.warning(f'Removing stale run lock {_lock_path} (owner process is gone).')
                os.remove(_lock_path)
            if os.path.exists(_lock_path):
                raise RuntimeError(
                    f"Experiment '{exp_name}' is already locked by a running process "
                    f"({_lock_path}). Refusing to run a duplicate that would corrupt "
                    f"summary.csv. If no such process exists, delete the lock file.")
            with open(_lock_path, 'w') as f:
                f.write(str(os.getpid()))
            _summary_path = os.path.join(output_dir, 'summary.csv')
            if os.path.exists(_summary_path):
                os.remove(_summary_path)

        decreasing = True if eval_metric == 'loss' else False
        saver = CheckpointSaver(
            model=model_uncompiled, optimizer=optimizer, args=args, model_ema=model_ema, amp_scaler=loss_scaler,
            checkpoint_dir=output_dir, recovery_dir=output_dir, decreasing=decreasing, max_history=args.checkpoint_hist)
        with open(os.path.join(output_dir, 'args.yaml'), 'w') as f:
            f.write(args_text)

    completed = False
    _trace = os.environ.get('TRAIN_TRACE') == '1'
    best_state = None
    if args.save_best_at_end and saver is not None:
        assert model_ema is None, '--save-best-at-end does not track an EMA model'
    try:
        for epoch in range(start_epoch, num_epochs):
            if args.distributed and hasattr(loader_train.sampler, 'set_epoch'):
                loader_train.sampler.set_epoch(epoch)
            else:
                torch.manual_seed(args.seed + epoch)
                np.random.seed(args.seed + epoch)
                _random.seed(args.seed + epoch)

            _sched_model = getattr(model, 'module', model)
            if hasattr(_sched_model, 'set_schedule_epoch'):
                _sched_model.set_schedule_epoch(epoch, num_epochs, optimizer)
                if lr_scheduler is not None:
                    lr_scheduler.step(epoch)

            _t_train0 = time.perf_counter()
            train_metrics = train_one_epoch(
                epoch, model, loader_train, optimizer, train_loss_fn, args,
                lr_scheduler=lr_scheduler, saver=saver, output_dir=output_dir,
                amp_autocast=amp_autocast, loss_scaler=loss_scaler, model_ema=model_ema, mixup_fn=mixup_fn,
                batch_aug=train_batch_fn, batch_mix=batch_mix)

            if args.distributed and args.dist_bn in ('broadcast', 'reduce'):
                if args.local_rank == 0:
                    _logger.info("Distributing BatchNorm running means and vars")
                distribute_bn(model, args.world_size, args.dist_bn == 'reduce')

            _t_val0 = time.perf_counter()
            eval_metrics, all_targets, all_preds = validate(
                model, loader_eval, validate_loss_fn, args,
                amp_autocast=amp_autocast, is_multi_class=args.num_classes > 2)
            _t_val1 = time.perf_counter()

            if model_ema is not None and not args.model_ema_force_cpu:
                if args.distributed and args.dist_bn in ('broadcast', 'reduce'):
                    distribute_bn(model_ema, args.world_size, args.dist_bn == 'reduce')
                ema_eval_metrics = validate(
                    model_ema.module, loader_eval, validate_loss_fn, args,
                    amp_autocast=amp_autocast, is_multi_class=args.num_classes > 2,
                    log_suffix=' (EMA)')
                if args.model_ema:
                    eval_metrics = ema_eval_metrics

            if lr_scheduler is not None:
                lr_scheduler.step(epoch + 1, eval_metrics[eval_metric])

            if output_dir is not None:
                _summary_csv = os.path.join(output_dir, 'summary.csv')
                update_summary(
                    epoch, train_metrics, eval_metrics, _summary_csv,
                    write_header=not os.path.exists(_summary_csv),
                    log_wandb=args.log_wandb and has_wandb)

            if saver is not None and args.save_best_at_end:
                save_metric = eval_metrics[eval_metric]
                if best_metric is None or (save_metric < best_metric if saver.decreasing else save_metric > best_metric):
                    best_metric, best_epoch = save_metric, epoch
                    best_state = {k: v.detach().to('cpu', copy=True) for k, v in model_uncompiled.state_dict().items()}
            elif saver is not None:
                save_metric = eval_metrics[eval_metric]
                if saver.best_metric is None:
                    improved = True
                elif saver.decreasing:
                    improved = save_metric < saver.best_metric
                else:
                    improved = save_metric > saver.best_metric
                last_epoch = epoch == num_epochs - 1
                if not args.save_every or improved or last_epoch or epoch % args.save_every == 0:
                    best_metric, best_epoch = saver.save_checkpoint(epoch, metric=save_metric)
            if _trace:
                _logger.info('trace epoch {0}: train {1:.2f}s | validate {2:.2f}s | post-validate {3:.2f}s'.format(
                    epoch, _t_val0 - _t_train0, _t_val1 - _t_val0, time.perf_counter() - _t_val1))
        completed = True

    except KeyboardInterrupt:
        pass
    finally:
        if output_dir is not None:
            _lock_path = os.path.join(output_dir, '.run.lock')
            try:
                if os.path.exists(_lock_path):
                    with open(_lock_path) as f:
                        if f.read().strip() == str(os.getpid()):
                            os.remove(_lock_path)
            except OSError:
                pass
    if best_state is not None and saver is not None and args.rank == 0:
        model_uncompiled.load_state_dict(best_state)
        saver.save_checkpoint(best_epoch, metric=best_metric)
        _logger.info('wrote model_best once at end of training (epoch {0}, {1} {2:.5f})'.format(
            best_epoch, eval_metric, best_metric))
    if best_metric is not None:
        _logger.info('*** Best metric: {0} (epoch {1})'.format(best_metric, best_epoch))

    if args.final_eval and completed and saver is not None and args.rank == 0:
        best_path = os.path.join(output_dir, 'model_best' + saver.extension)
        if os.path.exists(best_path):
            args.final_eval_epoch = best_epoch if best_epoch is not None else num_epochs - 1
            _final_eval(model, args, data_config, validate_loss_fn, amp_autocast, exp_name,
                        best_path, loader_eval)
        else:
            _logger.warning('final eval skipped: no model_best checkpoint was written')


if __name__ == '__main__':
    main()
