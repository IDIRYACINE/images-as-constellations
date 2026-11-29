#!/usr/bin/env python3
"""CPU preflight for the constellation input experiment (constellation.sh, data_aug/constellation.py).

Asserts:
  1. lossless: the scale-1 star band is the [0, 1] image, exactly;
  2. the links are a gradient: around every closed loop of four links they sum to zero;
  3. a constant image gives every star = its value and every link = 0;
  4. the star at scale s is the s x s block mean, and its links join adjacent blocks;
  5. shapes and band counts: const 4J, stars J per channel, gray or RGB, full resolution;
  6. build_wavelet dispatches const / stars from the trainer's args;
  7. hconst: lossless (scale-1 star = image), the stars are the hyperbolic Poisson extension
     (kernel (a / (a^2 + r^2))^2, checked against a direct sum), a constant stays constant,
     the up-link is the parent star minus the star;
  8. logpolar: shape kept, constant stays constant, a 90-degree rotation of the image is a
     shift of H/4 rows, a radial image is constant along each column;
  9. sr_<bb>_in<C> for every width constellation.sh uses builds, takes the bands and gives
     (B, num_classes); the plain models' state_dict keys are unchanged.
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from data_aug.constellation import ConstellationTransform, hyperbolic_stars, links_at, poisson_kernel, stars_at  # noqa: E402
from data_aug.logpolar import LogPolarTransform  # noqa: E402
from data_aug.wavelet import build_wavelet  # noqa: E402


def check_lossless():
    x = torch.rand(2, 3, 20, 20, dtype=torch.float64)
    y = ConstellationTransform("const", 3, gray=False).encode(x)
    for c in range(3):
        assert torch.equal(y[:, c * 12], x[:, c]), c
    print("ok  lossless: scale-1 star band == image")


def check_loops():
    x = torch.rand(1, 1, 24, 24, dtype=torch.float64)
    for s in (1, 2, 4):
        c = stars_at(x, s)
        h, v = links_at(c, s)[:, :, 0], links_at(c, s)[:, :, 1]
        # E^h[m, n] + E^v[m, n+s] - E^h[m+s, n] - E^v[m, n] = 0 wherever the loop fits
        loop = h[..., :-s, :-s] + v[..., :-s, s:] - h[..., s:, :-s] - v[..., :-s, :-s]
        assert loop.abs().max() < 1e-12, (s, loop.abs().max())
        d = links_at(c, s)[:, :, 2]
        assert torch.allclose(d[..., :-s, :-s], (h[..., :-s, :-s] + v[..., :-s, s:]), atol=1e-12), s
    print("ok  links are a gradient: loops sum to 0, diagonal = h then v")


def check_constant():
    for kind in ("const", "stars"):
        y = ConstellationTransform(kind, 3, gray=False)(torch.full((1, 3, 16, 16), 0.3))
        per = 4 if kind == "const" else 1
        for b in range(y.shape[1]):
            want = 0.3 if b % per == 0 else 0.0
            assert torch.allclose(y[:, b], torch.tensor(want), atol=1e-6), (kind, b)
    print("ok  constant image -> stars = its value, links = 0")


def check_blocks():
    x = torch.rand(1, 1, 16, 16, dtype=torch.float64)
    c = stars_at(x, 4)
    assert torch.allclose(c[0, 0, 3, 5], x[0, 0, 3:7, 5:9].mean())
    e = links_at(c, 4)
    assert torch.allclose(e[0, 0, 0, 3, 5], x[0, 0, 3:7, 9:13].mean() - x[0, 0, 3:7, 5:9].mean())
    assert torch.allclose(e[0, 0, 1, 3, 5], x[0, 0, 7:11, 5:9].mean() - x[0, 0, 3:7, 5:9].mean())
    print("ok  star = s x s block mean, links join adjacent blocks")


def check_shapes_and_dispatch():
    dc = {"mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225)}
    x = torch.randn(2, 3, 224, 224)
    assert isinstance(build_wavelet(SimpleNamespace(wavelet="logpolar", wavelet_levels=1, wavelet_rgb=False), dc),
                      LogPolarTransform)
    for kind, J, rgb, C in (("const", 3, False, 12), ("const", 3, True, 36), ("stars", 3, False, 3),
                            ("hconst", 3, False, 12), ("hconst", 3, True, 36), ("hstars", 3, True, 9),
                            ("pconst", 3, True, 36), ("uconst", 3, False, 12),
                            ("stars", 3, True, 9), ("const", 2, True, 24), ("stars", 4, False, 4)):
        T = build_wavelet(SimpleNamespace(wavelet=kind, wavelet_levels=J, wavelet_rgb=rgb), dc)
        assert isinstance(T, ConstellationTransform), T
        y = T(x)
        assert y.shape == (2, C, 224, 224) and T.out_channels() == C == len(T.band_names()), (kind, J, rgb, y.shape)
    print("ok  shapes: const 4J / stars J per channel at full resolution; build_wavelet dispatches")


def check_hyperbolic():
    x = torch.rand(2, 3, 40, 40, dtype=torch.float64)
    T = ConstellationTransform("hconst", 3, gray=False)
    y = T.encode(x)
    assert y.shape == (2, 36, 40, 40)
    assert torch.equal(y[:, 0], x[:, 0]), "scale-1 star is the image"
    a, R = 2.0, 16                                                   # s = 4, interior pixel
    k = poisson_kernel(a, R, torch.float64)
    direct = (x[0, 1, 20 - R:20 + R + 1, 20 - R:20 + R + 1] * k).sum()
    assert torch.allclose(hyperbolic_stars(x, 4)[0, 1, 20, 20], direct, atol=1e-10)
    r2 = torch.arange(-R, R + 1, dtype=torch.float64) ** 2
    raw = (a / (a * a + r2.view(-1, 1) + r2.view(1, -1))) ** 2
    assert torch.allclose(k / k[R, R], raw / raw[R, R]) and torch.isclose(k.sum(), torch.tensor(1.0, dtype=k.dtype)), "kernel"
    up = y[:, 12 + 8 + 3]                                            # channel 1, scale 4, up-link
    assert torch.allclose(up, (hyperbolic_stars(x, 8) - hyperbolic_stars(x, 4))[:, 1], atol=1e-10)
    yc = T(torch.full((1, 3, 32, 32), 0.3))
    for b in range(36):
        assert torch.allclose(yc[:, b], torch.tensor(0.3 if b % 4 == 0 else 0.0), atol=1e-5), b
    print("ok  hconst: lossless, hyperbolic Poisson stars (vs direct sum), up-links, constant image")


def check_logpolar():
    T = LogPolarTransform()
    x = torch.rand(2, 3, 32, 32)
    y = T(x)
    assert y.shape == x.shape
    assert torch.allclose(T(torch.full((1, 3, 32, 32), -0.7)), torch.tensor(-0.7), atol=1e-6)
    yr = T(torch.rot90(x, 1, (-2, -1)))
    assert any(torch.allclose(yr, torch.roll(y, k, -2), atol=1e-5) for k in (8, -8)), "rotation -> row shift"
    i, j = torch.meshgrid(torch.arange(32.), torch.arange(32.), indexing="ij")
    radial = torch.cos(((i - 15.5) ** 2 + (j - 15.5) ** 2).sqrt() / 3).expand(1, 1, 32, 32)
    yr = T(radial)
    assert (yr - yr.mean(-2, keepdim=True)).abs().max() < 2e-2, "radial image -> constant columns"
    print("ok  logpolar: shape, constant, rotation = row shift, radial = constant columns")


def check_pretrained_stem():
    """_inpt<n>x<per> at step 0 == the plain model on the image: same backbone weights (same seed),
    pretrained filters copied onto the image bands, zero filters on the rest."""
    import models.backbones.net as sr  # noqa: F401
    from timm.models import create_model
    mean = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
    for bb in ("shf05", "sqz11", "mnv3s"):
        for kind, rgb in (("const", True), ("hconst", True), ("const", False), ("hconst", False)):
            n = 3 if rgb else 1
            torch.manual_seed(0)
            plain = create_model(f"sr_{bb}", pretrained=False, num_classes=5).eval()
            torch.manual_seed(0)
            pt = create_model(f"sr_{bb}_inpt{n}x12", pretrained=False, num_classes=5).eval()
            pt.fc.load_state_dict(plain.fc.state_dict())
            img = torch.rand(2, 3, 64, 64)
            if not rgb:
                img = img[:, :1].expand(-1, 3, -1, -1)                 # breast: 3 equal channels
            x = (img - mean) / std                                     # the batch the loader gives
            T = ConstellationTransform(kind, 3, tuple(mean.flatten().tolist()), tuple(std.flatten().tolist()),
                                       gray=not rgb)
            with torch.no_grad():
                a, b = plain(x), pt(T(x))
            assert torch.allclose(a, b, atol=1e-4), (bb, kind, rgb, (a - b).abs().max())
            assert pt.stem.weight[:, 3:].abs().max() == 0 and pt.stem.in_channels == 3 + n * 11
            body_keys = {k for k in plain.state_dict() if not k.startswith("fc.")}
            stem_keys = {k for k in body_keys if plain.state_dict()[k].shape != pt.state_dict()[k].shape}
            assert all(torch.equal(plain.state_dict()[k], pt.state_dict()[k]) for k in body_keys - stem_keys), bb
    print("ok  _inpt models: step 0 == plain pretrained model on the image (const, hconst; gray, RGB)")


def check_models():
    import models.backbones.net as sr  # noqa: F401
    from timm.models import create_model
    for bb in ("shf05", "sqz11", "mnv3s"):
        for C in (12, 36, 3, 9):
            m = create_model(f"sr_{bb}_in{C}", pretrained=False, num_classes=5).eval()
            with torch.no_grad():
                assert m(torch.randn(2, C, 224, 224)).shape == (2, 5), (bb, C)
        plain = create_model(f"sr_{bb}", pretrained=False, num_classes=2)
        assert not any(k.startswith("inp.") for k in plain.state_dict()), bb
    print("ok  sr_<bb>_in12 / in36 / in3 / in9 forward on 224 input; plain models unchanged")


if __name__ == "__main__":
    check_lossless()
    check_loops()
    check_constant()
    check_blocks()
    check_hyperbolic()
    check_logpolar()
    check_shapes_and_dispatch()
    check_pretrained_stem()
    check_models()
    print("constellation_check: all passed")
