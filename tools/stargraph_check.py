#!/usr/bin/env python3
"""CPU preflight for the star-graph networks (stargraph.sh, models/stargraph/net.py).

Asserts:
  1. the grid gathers: shift, children, to_children index the neighbours they claim to;
  2. the Poincare-ball maps: logmap0 inverts expmap0, 0 is the identity of Moebius addition,
     the distance from the origin is 2/sqrt(c) artanh(sqrt(c) |y|) and is symmetric, project
     keeps points inside the ball;
  3. the graph: change one level-0 star (one 8x8 block) and run ONE layer -- exactly the star,
     its 4 same-level neighbours and its 3 siblings (through the shared parent) change at
     level 0; nothing else. For gnn, cellgnn and hgnn;
  4. the input is lossless: the level-0 node inputs contain the whole image;
  5. every model builds, gives finite (B, num_classes) on a 224 input and on a gray image
     repeated to 3 channels, every parameter receives a gradient, and pretrained=True refuses.
"""

from __future__ import annotations

import math
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import models.stargraph.net as sg  # noqa: E402


def check_gathers():
    x = torch.arange(16.).view(1, 1, 4, 4)
    assert sg.shift(x, 0, 1)[0, 0, 1, 2] == x[0, 0, 1, 3] and sg.shift(x, 0, 1)[0, 0, 1, 3] == 0
    assert sg.shift(x, -1, 0)[0, 0, 2, 1] == x[0, 0, 1, 1] and sg.shift(x, -1, 0)[0, 0, 0, 1] == 0
    ch = sg.children(x)                                          # (1, 1, 4, 2, 2)
    assert sorted(ch[0, 0, :, 1, 0].tolist()) == sorted(x[0, 0, 2:4, 0:2].flatten().tolist())
    p = torch.arange(4.).view(1, 1, 2, 2)
    assert torch.equal(sg.children(sg.to_children(p))[0, 0], p[0, 0].expand(4, 2, 2))
    print("ok  grid gathers: shift, children, to_children")


def check_ball():
    c = torch.tensor(0.7, dtype=torch.float64)
    v = torch.randn(4, 8, 3, 3, dtype=torch.float64)
    y = sg.expmap0(v, c)
    assert (y.norm(dim=1) < 1 / c.sqrt()).all()
    assert torch.allclose(sg.logmap0(y, c), v, atol=1e-8)
    assert torch.allclose(sg.mobius_add(torch.zeros_like(y), y, c), y, atol=1e-12)
    d0 = sg.hdist(torch.zeros_like(y), y, c)
    assert torch.allclose(d0, 2 / c.sqrt() * torch.atanh(c.sqrt() * y.norm(dim=1, keepdim=True)), atol=1e-8)
    z = sg.expmap0(torch.randn_like(v), c)
    assert torch.allclose(sg.hdist(y, z, c), sg.hdist(z, y, c), atol=1e-8)
    moebius = 2 / c.sqrt() * torch.atanh(c.sqrt() * sg.mobius_add(-y, z, c).norm(dim=1, keepdim=True))
    assert torch.allclose(sg.hdist(y, z, c), moebius, atol=1e-6), "closed form != Moebius form"
    far = torch.randn_like(v) * 100
    assert (sg.project(far, c).norm(dim=1) < 1 / c.sqrt()).all()
    print("ok  Poincare ball: exp/log inverse, Moebius identity, distance from 0, symmetry, projection")


def check_graph_structure():
    for kind in ("gnn", "cellgnn", "hgnn", "gnn_noedge"):
        torch.manual_seed(0)
        m = sg.StarGraphNet(kind, num_classes=3, width=16, depth=2).eval()
        x = torch.randn(1, 3, 64, 64)                            # levels 8x8, 4x4, 2x2
        y = x.clone()
        y[..., 24:32, 32:40] += 1.0                              # level-0 star (3, 4)
        with torch.no_grad():
            a = m.forward_nodes(x, depth=1)[0]
            b = m.forward_nodes(y, depth=1)[0]
        changed = {(i, j) for i in range(8) for j in range(8) if (a[0, :, i, j] - b[0, :, i, j]).abs().max() > 1e-6}
        want = {(3, 4), (2, 4), (4, 4), (3, 3), (3, 5)} | {(2, 4), (2, 5), (3, 4), (3, 5)}
        assert changed == want, (kind, sorted(changed))
    # gnn_flat: no parent edge, so the siblings stay put -- only the star and its 4 neighbours
    torch.manual_seed(0)
    m = sg.StarGraphNet("gnn_flat", num_classes=3, width=16, depth=2).eval()
    x = torch.randn(1, 3, 64, 64); y = x.clone(); y[..., 24:32, 32:40] += 1.0
    with torch.no_grad():
        a, b = m.forward_nodes(x, depth=1), m.forward_nodes(y, depth=1)
    changed = {(i, j) for i in range(8) for j in range(8) if (a[0][0, :, i, j] - b[0][0, :, i, j]).abs().max() > 1e-6}
    assert changed == {(3, 4), (2, 4), (4, 4), (3, 3), (3, 5)}, sorted(changed)
    print("ok  one layer reaches exactly the star, its 4 neighbours and its 3 siblings (gnn, cellgnn, hgnn,"
          " gnn_noedge); gnn_flat: no siblings")


def check_lossless():
    x = torch.randn(2, 3, 64, 64)
    assert torch.equal(F.pixel_shuffle(F.pixel_unshuffle(x, sg.PATCH), sg.PATCH), x)
    print("ok  level-0 node inputs hold the whole image (raw 8x8 blocks)")


def check_models():
    from timm.models import create_model
    for name in sg.STARGRAPH_MODELS:
        torch.manual_seed(0)
        m = create_model(name, pretrained=False, num_classes=5)
        for x in (torch.randn(2, 3, 224, 224), torch.randn(2, 1, 224, 224).expand(-1, 3, -1, -1)):
            m.zero_grad()
            y = m(x)
            assert y.shape == (2, 5) and torch.isfinite(y).all(), name
            y.sum().backward()
            missing = [n for n, p in m.named_parameters() if p.grad is None]
            assert not missing, (name, missing)
        try:
            create_model(name, pretrained=True, num_classes=5)
            raise AssertionError(f"{name}: pretrained=True must refuse")
        except ValueError:
            pass
        n = sum(p.numel() for p in m.parameters())
        print(f"ok  {name}: {n / 1e6:.3f}M params, forward/backward on RGB and gray, refuses pretrained")


if __name__ == "__main__":
    check_gathers()
    check_ball()
    check_graph_structure()
    check_lossless()
    check_models()
    print("stargraph_check: all passed")
