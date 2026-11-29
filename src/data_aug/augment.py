from __future__ import annotations

from .cpu_aug import CpuAugment
from .gpu_aug import GpuAugment


def build_augment(args, data_config, interpolation, *, mixup_active, num_aug_splits, logger=None):
    if args.aug_device == 'cpu':
        return CpuAugment(args, data_config, interpolation)
    if args.aug_device != 'gpu':
        raise ValueError(f'--aug-device {args.aug_device!r}: expected cpu or gpu')
    unsupported = [name for name, bad in (
        ('mixup/cutmix', mixup_active), ('aug splits', num_aug_splits > 0), ('random erasing', args.reprob > 0),
        ('auto-augment', bool(args.aa)), ('vflip', args.vflip > 0), ('--no-aug', args.no_aug),
        ('--no-prefetcher', not args.prefetcher)) if bad]
    if unsupported:
        raise ValueError('--aug-device gpu does not support: ' + ', '.join(unsupported))
    aug = GpuAugment(size=data_config['input_size'][-1], scale=args.scale, ratio=args.ratio,
                     hflip=args.hflip, color_jitter=args.color_jitter, mean=data_config['mean'],
                     std=data_config['std'], seed=args.seed, interpolation=interpolation)
    if logger is not None:
        logger.warning('AUGMENTATION ON THE GPU: %s -- not bit-identical to --aug-device cpu; '
                       'do not mix with CPU-augmented runs of the same dataset', aug)
    return aug
