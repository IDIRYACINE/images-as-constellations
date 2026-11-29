"""StarStem-C (hys_<bb>_cellgnn_coarse): StarStem with the star graph on the two coarse levels only.

    stem       as hys_<bb>_cellgnn: the pretrained stem cut at stride 8, plus the block mean / std,
               gives one star per 8x8 block (28x28 on a 224 input)
    graph      the star graph of hys_cellgnn (same StarLayer, 2-cells, h / v / up links, depth 4,
               width 96) on the 14x14 and 7x7 levels only (245 stars). A 14x14 star starts from the
               mean of its four fine stars plus its own block mean / std, so every fine star
               contributes, but no message passing runs over the fine level.
    readout    mean over the stars of each graph level, concatenated, linear head

The cost control is hys_<bb>_cellgnn48 (models/hybrid/net.py): the full graph at width 48.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from timm.models import register_model
except ImportError:  # pragma: no cover
    from utility.registry import register_model

from models.backbones.net import _BACKBONES
from models.hybrid.net import STEM_CUT
from models.stargraph.net import EPS, PATCH, StarLayer, _conv, edge_masks, shift, to_children

LEVELS = 2         # graph levels: 14x14 and 7x7 (16 and 32 px blocks); the 8 px stars feed level 0


class CoarseStarNet(nn.Module):
    def __init__(self, backbone: str, num_classes: int, pretrained: bool, width: int = 96,
                 depth: int = 4, drop: float = 0.1, drop_head: float = 0.2):
        super().__init__()
        n, c = STEM_CUT[backbone]
        D = width
        self.num_classes = num_classes
        self.stem = nn.Sequential(*list(_BACKBONES[backbone](pretrained)[3].children())[:n])
        self.stem_bn = nn.BatchNorm2d(c)
        self.patch_embed = _conv(c + 2 * 3, D)
        self.stat_embed = nn.ModuleList(_conv(2 * 3, D) for _ in range(LEVELS))
        self.level_emb = nn.Parameter(torch.zeros(LEVELS + 1, D))   # 0 = the fine stars
        nn.init.normal_(self.level_emb, std=0.02)
        self.edge_embed = _conv(2 * 3, D)
        self.type_emb = nn.Parameter(torch.zeros(3, D))             # h, v, up
        self.layers = nn.ModuleList(StarLayer(D, LEVELS, True, False, drop, update_edges=i < depth - 1)
                                    for i in range(depth))
        self.num_features = D * LEVELS
        self.head_drop = nn.Dropout(drop_head)
        self.fc = nn.Linear(self.num_features, num_classes)

    def get_classifier(self):
        return self.fc

    @staticmethod
    def stars(x):
        """Block mean and std per channel at 8, 16, 32 px, (B, 2C, H/s, W/s) each."""
        out = []
        for l in range(LEVELS + 1):
            s = PATCH * 2 ** l
            m = F.avg_pool2d(x, s)
            sd = (F.avg_pool2d(x * x, s) - m * m).clamp_min(0).add(EPS).sqrt()
            out.append((m, sd))
        return out

    def build(self, x):
        H, W = x.shape[-2:]
        if H % (PATCH * 2 ** LEVELS) or W % (PATCH * 2 ** LEVELS):
            raise ValueError(f"the graph needs H, W multiples of {PATCH * 2 ** LEVELS}, got {H}x{W}")
        st = self.stars(x)
        f = self.stem(x)
        if f.shape[-2:] != st[0][0].shape[-2:]:
            f = F.interpolate(f, size=st[0][0].shape[-2:], mode="bilinear", align_corners=False)
        h0 = self.patch_embed(torch.cat([self.stem_bn(f), *st[0]], 1)) + self.level_emb[0].view(1, -1, 1, 1)
        hs, prev = [], h0
        for l in range(LEVELS):
            prev = F.avg_pool2d(prev, 2) + self.stat_embed[l](torch.cat(st[l + 1], 1)) \
                + self.level_emb[l + 1].view(1, -1, 1, 1)
            hs.append(prev)
        masks = [edge_masks(*h.shape[-2:], x.device) for h in hs]
        eh, ev, eu = [], [], []
        for l in range(LEVELS):
            m, sd = st[l + 1]
            mh, mv, _ = masks[l]
            eh.append((self.edge_embed(torch.cat([shift(m, 0, 1) - m, shift(sd, 0, 1) - sd], 1))
                       + self.type_emb[0].view(1, -1, 1, 1)) * mh)
            ev.append((self.edge_embed(torch.cat([shift(m, 1, 0) - m, shift(sd, 1, 0) - sd], 1))
                       + self.type_emb[1].view(1, -1, 1, 1)) * mv)
            if l + 1 < LEVELS:
                pm, psd = st[l + 2]
                eu.append(self.edge_embed(torch.cat([to_children(pm) - m, to_children(psd) - sd], 1))
                          + self.type_emb[2].view(1, -1, 1, 1))
        return h0, st, hs, eh, ev, eu, masks

    def forward_nodes(self, x):
        h0, st, hs, eh, ev, eu, masks = self.build(x)
        for layer in self.layers:
            delta, eh, ev, eu = layer(hs, eh, ev, eu, masks)
            hs = [h + d for h, d in zip(hs, delta)]
        return hs

    def forward_features(self, x):
        return torch.cat([h.mean((2, 3)) for h in self.forward_nodes(x)], 1)

    def forward(self, x):
        return self.fc(self.head_drop(self.forward_features(x)))


COARSE_MODELS = tuple(f"hys_{b}_cellgnn_coarse" for b in STEM_CUT)


def _coarse_factory(backbone: str):
    def f(pretrained: bool = False, num_classes: int = 2, **kwargs) -> nn.Module:
        return CoarseStarNet(backbone, num_classes, pretrained)
    f.__name__ = f"hys_{backbone}_cellgnn_coarse"
    return f


for _b in STEM_CUT:
    globals()[f"hys_{_b}_cellgnn_coarse"] = register_model(_coarse_factory(_b))
