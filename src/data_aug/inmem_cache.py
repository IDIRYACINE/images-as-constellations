import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class InMemoryCache(Dataset):

    def __init__(self, dataset):
        self.dataset = dataset
        self._cache = {}

        self.reader = getattr(dataset, 'reader', None)
        self.transform = getattr(dataset, 'transform', None)
        self.target_transform = getattr(dataset, 'target_transform', None)
        self._tensor_requested = False
        self._tensor_active = False
        self._tensor_reason = 'not requested'
        self._flips = ()
        self._normalize = None
        if self.reader is None:
            raise AttributeError(
                "InMemoryCache expects a timm ImageDataset exposing `.reader`; "
                f"got {type(dataset).__name__} with no `.reader` attribute. "
                "Cache the reader-level output, not the transformed output."
            )

    def __len__(self):
        return len(self.dataset)

    def _decode(self, index):
        img, target = self.reader[index]
        if not isinstance(img, Image.Image):
            img = Image.open(img)
        img = img.convert(getattr(self.reader, 'img_mode', None) or 'RGB')
        return img, target

    def preload(self, threads=None):
        missing = [i for i in range(len(self)) if i not in self._cache]
        with ThreadPoolExecutor(max_workers=threads or min(16, os.cpu_count() or 1)) as pool:
            for i, item in zip(missing, pool.map(self._decode, missing)):
                self._cache[i] = item
        return len(self._cache)


    @property
    def tensor_cache_active(self) -> bool:
        return self.__dict__.get('_tensor_active', False)

    @property
    def tensor_cache_reason(self) -> str:
        return self.__dict__.get('_tensor_reason', '')

    def request_tensor_cache(self):
        object.__setattr__(self, '_tensor_requested', True)
        self._try_freeze(self.__dict__.get('transform'))

    def __setattr__(self, name, value):
        object.__setattr__(self, name, value)
        if name == 'transform' and self.__dict__.get('_tensor_requested'):
            self._try_freeze(value)

    def _cached_hw(self):
        if not self._cache:
            return None, 'cache is empty (preload() must run first)'
        hw = None
        for img, _ in self._cache.values():
            if isinstance(img, torch.Tensor):
                cur = (int(img.shape[-2]), int(img.shape[-1]))
                if img.ndim != 3 or img.shape[0] != 3 or img.dtype != torch.uint8:
                    return None, f'cached tensor is not uint8 CHW RGB: {tuple(img.shape)} {img.dtype}'
            else:
                if img.mode != 'RGB':
                    return None, f'cached image mode is {img.mode}, not RGB'
                cur = (img.size[1], img.size[0])
            if hw is None:
                hw = cur
            elif cur != hw:
                return None, f'cached images differ in size ({hw} vs {cur})'
        return hw, ''

    def _try_freeze(self, transform):
        hw, why = self._cached_hw()
        if hw is None:
            self._set_tensor_mode(False, why)
            return
        try:
            flips, normalize = _noop_spec(transform, hw)
        except ValueError as e:
            self._set_tensor_mode(False, str(e))
            return
        self._cache_as_tensors()
        object.__setattr__(self, '_flips', tuple(flips))
        object.__setattr__(self, '_normalize', normalize)
        self._set_tensor_mode(True, 'no-op crop at %dx%d, flips %s, %s' % (
            hw[0], hw[1], flips or 'none', 'uint8 for the prefetcher' if normalize is None else 'float+Normalize'))

    def _set_tensor_mode(self, active, reason):
        if not active and self.__dict__.get('_tensor_active'):
            self._cache_as_pil()
        object.__setattr__(self, '_tensor_active', bool(active))
        object.__setattr__(self, '_tensor_reason', reason)

    def _cache_as_tensors(self):
        for i, (img, target) in self._cache.items():
            if isinstance(img, torch.Tensor):
                continue
            arr = np.array(img, dtype=np.uint8, copy=True)
            self._cache[i] = (torch.from_numpy(arr).permute(2, 0, 1).contiguous(), target)

    def _cache_as_pil(self):
        for i, (img, target) in self._cache.items():
            if isinstance(img, torch.Tensor):
                self._cache[i] = (Image.fromarray(img.permute(1, 2, 0).numpy(), 'RGB'), target)

    def __getitem__(self, index):
        cached = self._cache.get(index)
        if cached is None:
            cached = self._decode(index)
            self._cache[index] = cached
        img, target = cached

        if self._tensor_active and isinstance(img, torch.Tensor):
            x = img if self._normalize is None else img.to(dtype=torch.get_default_dtype()).div(255)
            for kind, p in self._flips:
                if kind == 'cj':
                    torch.randperm(4)
                elif torch.rand(1) < p:
                    x = x.flip(-1 if kind == 'h' else -2)
            if self._normalize is not None:
                x = self._normalize(x)
            elif x is img:
                x = img.clone()
            if self.target_transform is not None:
                target = self.target_transform(target)
            return x, target

        if self.transform is not None:
            img = self.transform(img)
        if self.target_transform is not None:
            target = self.target_transform(target)
        return img, target

    def __getattr__(self, name):
        try:
            dataset = self.__dict__['dataset']
        except KeyError:
            raise AttributeError(name) from None
        return getattr(dataset, name)


def _noop_spec(transform, hw):
    ts = list(getattr(transform, 'transforms', None) or ())
    if not ts:
        raise ValueError(f'transform is not a Compose: {type(transform).__name__}')
    names = [type(x).__name__ for x in ts]
    i = 0
    first = ts[0]
    if names[0] == 'RandomResizedCropAndInterpolation':
        scale, ratio = tuple(float(v) for v in first.scale), tuple(float(v) for v in first.ratio)
        if scale != (1.0, 1.0) or ratio != (1.0, 1.0):
            raise ValueError(f'random crop is not a no-op: scale={scale} ratio={ratio}')
        size = first.size if isinstance(first.size, (tuple, list)) else (first.size, first.size)
        if tuple(int(v) for v in size) != tuple(hw):
            raise ValueError(f'crop size {tuple(size)} differs from cached image size {hw}')
        i = 1
    elif names[0] == 'RandomResizedCrop':
        raise ValueError('torchvision RandomResizedCrop consumes the torch RNG; skipping it would shift the flip stream')
    elif names[0] == 'Resize':
        size = first.size
        ok = (isinstance(size, int) and hw[0] == hw[1] == size) or \
             (isinstance(size, (tuple, list)) and tuple(int(v) for v in size) == tuple(hw))
        if not ok:
            raise ValueError(f'Resize({size}) is not the identity on {hw}')
        i = 1
        if len(ts) > 1 and names[1] == 'CenterCrop':
            cs = ts[1].size
            cs = (cs, cs) if isinstance(cs, int) else tuple(int(v) for v in cs)
            if cs != tuple(hw):
                raise ValueError(f'CenterCrop({cs}) is not the identity on {hw}')
            i = 2
    else:
        raise ValueError(f'unsupported first transform {names[0]}')
    flips, seen_tensor, normalize, uint8_out = [], False, None, False
    for x, n in zip(ts[i:], names[i:]):
        if n == 'RandomHorizontalFlip' and not seen_tensor:
            flips.append(('h', float(x.p)))
        elif n == 'RandomVerticalFlip' and not seen_tensor:
            flips.append(('v', float(x.p)))
        elif n == 'ColorJitter' and not seen_tensor:
            if any(getattr(x, a, None) is not None for a in ('brightness', 'contrast', 'saturation', 'hue')):
                raise ValueError(f'ColorJitter is active: {x}')
            flips.append(('cj', 0.0))
        elif n in ('ToTensor', 'MaybeToTensor') and not seen_tensor:
            seen_tensor = True
        elif n in ('PILToTensor', 'MaybePILToTensor', 'ToNumpy') and not seen_tensor:
            seen_tensor, uint8_out = True, True
        elif n == 'Normalize' and seen_tensor and normalize is None:
            normalize = x
        else:
            raise ValueError(f'unsupported transform {n} at position {names.index(n)}: {x}')
    if not seen_tensor or (normalize is None) != uint8_out:
        raise ValueError(f'expected ... ToTensor, Normalize (or a uint8 PILToTensor ending) at the end; got {names}')
    return flips, normalize
