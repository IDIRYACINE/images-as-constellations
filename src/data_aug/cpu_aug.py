from __future__ import annotations


class CpuAugment:
    device = 'cpu'
    batch_fn = None

    def __init__(self, args, data_config, interpolation):
        self.no_aug = args.no_aug
        self.re_prob, self.re_mode, self.re_count, self.re_split = args.reprob, args.remode, args.recount, args.resplit
        self.scale, self.ratio = args.scale, args.ratio
        self.hflip, self.vflip = args.hflip, args.vflip
        self.color_jitter = args.color_jitter
        self.auto_augment = args.aa
        self.interpolation = interpolation
        self.mean, self.std = data_config['mean'], data_config['std']

    def loader_kwargs(self):
        return dict(
            no_aug=self.no_aug,
            re_prob=self.re_prob, re_mode=self.re_mode, re_count=self.re_count, re_split=self.re_split,
            scale=self.scale, ratio=self.ratio, hflip=self.hflip, vflip=self.vflip,
            color_jitter=self.color_jitter, auto_augment=self.auto_augment,
            interpolation=self.interpolation, mean=self.mean, std=self.std,
        )

    def __repr__(self):
        return (f'CpuAugment(scale={tuple(self.scale)}, ratio={tuple(self.ratio)}, hflip={self.hflip}, '
                f'vflip={self.vflip}, color_jitter={self.color_jitter}, auto_augment={self.auto_augment}, '
                f're_prob={self.re_prob}, interpolation={self.interpolation!r}, no_aug={self.no_aug})')
