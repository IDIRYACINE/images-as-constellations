#!/usr/bin/env python3
"""CPU preflight for the CNN + star-graph hybrids (hybrid.sh, models/hybrid/net.py).

Asserts:
  1. StarGraphNet.embed0 is the old inline level-0 embedding (the refactor changes no output);
  2. serial: the stem is cut at stride 8 with the channels STEM_CUT claims, its weights are the
     ImageNet ones with pretrained=True and differ without, and the level-0 grid is 28x28;
  3. parallel: at init the logits are exactly those of the plain sr_<bb> built with the same seed
     (pretrained and not), and the zero GNN head still receives a gradient;
  4. every registered hybrid builds, gives finite (B, num_classes) on a 224 input and on a gray
     image repeated to 3 channels, and every parameter receives a gradient;
  5. the MLP control hys_<bb>_mlp is what it claims to be: the same stars as hys_<bb>_cellgnn
     (given the shared weights, its readout equals the graph model's readout before any message
     passing), no message-passing layer left, and a parameter count within 3% of it.
"""

from __future__ import annotations

import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import models.hybrid.net as hy  # noqa: E402
import models.backbones.net as sr  # noqa: E402
import models.stargraph.net as sg  # noqa: E402

BACKBONES = tuple(hy.STEM_CUT)


def check_embed0():
    torch.manual_seed(0)
    m = sg.StarGraphNet("cellgnn", num_classes=3).eval()
    x = torch.randn(2, 3, 224, 224)
    st0 = m.stars(x)[0]
    old = m.patch_embed(torch.cat([F.pixel_unshuffle(x, sg.PATCH), *st0], 1))
    assert torch.equal(m.embed0(x, st0), old)
    print("ok  StarGraphNet.embed0 == the former inline level-0 embedding")


def check_serial():
    x = torch.randn(2, 3, 224, 224)
    for bb in BACKBONES:
        n, c = hy.STEM_CUT[bb]
        ref = list(sr._BACKBONES[bb](True)[3].children())[:n]
        m = hy.SerialStarNet(bb, "cellgnn", 5, pretrained=True).eval()
        cut = m.stem(x)
        assert cut.shape[1] == c and cut.shape[-1] in (27, 28), (bb, tuple(cut.shape))
        ref_sd = torch.nn.Sequential(*ref).state_dict()
        assert all(torch.equal(v, ref_sd[k]) for k, v in m.stem.state_dict().items()), bb
        rnd = hy.SerialStarNet(bb, "cellgnn", 5, pretrained=False)
        first = next(iter(ref_sd))
        assert not torch.equal(rnd.stem.state_dict()[first], ref_sd[first]), bb
        with torch.no_grad():
            h0 = m.build(x)[0][0]
        assert h0.shape[-2:] == (28, 28), (bb, tuple(h0.shape))
        print(f"ok  hys_{bb}: stem {c} ch at {cut.shape[-1]}x{cut.shape[-1]} -> stars 28x28, "
              f"ImageNet weights with pretrained=True only")


def check_parallel():
    x = torch.randn(2, 3, 224, 224)
    for bb in BACKBONES:
        for pretrained in (True, False):
            torch.manual_seed(7)
            plain = sr.BackboneNet(bb, "", 5, pretrained).eval()
            torch.manual_seed(7)
            m = hy.ParallelStarNet(bb, "cellgnn", 5, pretrained).eval()
            with torch.no_grad():
                assert torch.equal(m(x), plain(x)), (bb, pretrained)
        m.train()
        m(x).sum().backward()
        assert m.gnn.fc.weight.grad.abs().sum() > 0, bb
        assert len(m.state_dict()) == len(set(id(v) for v in m.state_dict().values())), bb
        print(f"ok  hyp_{bb}: logits at init == plain sr_{bb} (pretrained and not); GNN head gets a gradient")


def check_mlp_control():
    """The control must differ from hys_<bb>_cellgnn in exactly one thing: the message passing.

    Shared weights are copied from the graph model, so that what is compared is the computation
    and not the initialisation; the control's readout must then equal the graph model's readout
    taken before its first layer (forward_nodes with depth=0).
    """
    from timm.models import create_model
    x = torch.randn(2, 3, 224, 224)
    for bb in BACKBONES:
        g = create_model(f"hys_{bb}_cellgnn", pretrained=False, num_classes=5).eval()
        p = create_model(f"hys_{bb}_mlp", pretrained=False, num_classes=5).eval()
        shared = ("stem.", "stem_bn.", "patch_embed.", "stat_embed.", "level_emb")
        gsd = g.state_dict()
        psd = p.state_dict()
        copied = {k: gsd[k] for k in psd if k.startswith(shared) and k in gsd}
        assert copied, bb
        psd.update(copied)
        p.load_state_dict(psd)
        assert not list(p.layers), bb
        with torch.no_grad():
            ref = torch.cat([h.mean((2, 3)) for h in g.forward_nodes(x, depth=0)], 1)
            got = p.forward_features(x)
        assert torch.allclose(got, ref, atol=1e-6), (bb, (got - ref).abs().max().item())
        ng = sum(t.numel() for t in g.parameters())
        np_ = sum(t.numel() for t in p.parameters())
        assert abs(np_ / ng - 1) <= 0.03, (bb, ng, np_)
        print(f"ok  hys_{bb}_mlp: same stars as hys_{bb}_cellgnn, no message passing, "
              f"{np_ / 1e6:.3f}M params vs {ng / 1e6:.3f}M ({np_ / ng:.3f}x)")


def check_models():
    from timm.models import create_model
    import models.hybrid.coarse as coarse
    for name in hy.HYBRID_MODELS + hy.NARROW_MODELS + hy.MLP_MODELS + coarse.COARSE_MODELS:
        if not name.endswith(("_cellgnn", "_gnn", "_cellgnn48", "_cellgnn_coarse", "_mlp")):
            continue                                     # the other kinds differ only in the GNN
        torch.manual_seed(0)
        m = create_model(name, pretrained=False, num_classes=5)
        for x in (torch.randn(2, 3, 224, 224), torch.randn(2, 1, 224, 224).expand(-1, 3, -1, -1)):
            m.zero_grad()
            y = m(x)
            assert y.shape == (2, 5) and torch.isfinite(y).all(), name
            y.sum().backward()
            missing = [n for n, p in m.named_parameters() if p.grad is None]
            assert not missing, (name, missing)
        n = sum(p.numel() for p in m.parameters())
        print(f"ok  {name}: {n / 1e6:.3f}M params, forward/backward on RGB and gray")


if __name__ == "__main__":
    check_embed0()
    check_serial()
    check_parallel()
    check_mlp_control()
    check_models()
    print("hybrid_check: all passed")
