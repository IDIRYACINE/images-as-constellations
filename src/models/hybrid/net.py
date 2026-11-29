"""Hybrids of an ImageNet-pretrained CNN and a star-graph network, as timm entrypoints.

The star-graph nets (models/stargraph/net.py) are the best from-scratch models on DermaMNIST but
have no pretraining; the pretrained CNNs (models/backbones/net.py) are better still. Two ways to
put the two together:

    hys_<bb>_<kind>   SERIAL. The first stages of the pretrained backbone, cut at stride 8, give
                      one feature vector per 8x8 block -- exactly the level-0 star grid (28x28 on a
                      224 input). Those features, plus the block's per-channel mean and std, are the
                      level-0 star inputs in place of the raw 64-pixel block; coarser stars and
                      links are built as in star_<kind>. The deep part of the CNN is dropped.
                          shf05  conv1, maxpool, stage2        48 ch  28x28
                          sqz11  features[:6] (conv, 2 Fire)  128 ch  27x27 -> bilinear 28x28
                          mnv3s  features[:4]                  24 ch  28x28
                      The stem features go through a BatchNorm before the 1x1 star embedding, so
                      the scratch GNN sees them at unit scale whatever the backbone.
                      --no-pretrained gives the same network with a random stem (the control: what
                      the ImageNet filters add).
    hyp_<bb>_<kind>   PARALLEL. The full pretrained CNN on the image and star_<kind> beside it on
                      the same image; logits = CNN head + GNN head. The GNN head starts at zero, so
                      at step 0 the model computes exactly what the plain pretrained sr_<bb> does
                      (the CNN is built first, so with the same seed it IS that model's init).
    hys_<bb>_mlp      SERIAL, WITHOUT THE GRAPH. The control that separates the graph network from
                      the truncation of the backbone: same stem, same stars, same readout, no
                      message passing, parameter-matched (SerialPoolNet below).

All are trained end to end with one learning rate (the constellation protocol).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from timm.models import register_model
except ImportError:  # pragma: no cover
    from utility.registry import register_model

from models.backbones.net import _BACKBONES, BackboneNet
from models.stargraph.net import KINDS, StarGraphNet, _conv

# backbone -> (number of `spatial` modules kept, channels at the cut); the cut is at stride 8
STEM_CUT = {"shf05": (3, 48), "sqz11": (6, 128), "mnv3s": (4, 24)}


class SerialStarNet(StarGraphNet):
    def __init__(self, backbone: str, kind: str, num_classes: int, pretrained: bool, width: int = 96):
        super().__init__(kind, num_classes=num_classes, width=width)
        n, c = STEM_CUT[backbone]
        spatial = _BACKBONES[backbone](pretrained)[3]
        self.stem = nn.Sequential(*list(spatial.children())[:n])
        self.stem_bn = nn.BatchNorm2d(c)
        self.patch_embed = _conv(c + 2 * 3, self.patch_embed.out_channels)

    def embed0(self, x, st0):
        f = self.stem(x)
        if f.shape[-2:] != st0[0].shape[-2:]:
            f = F.interpolate(f, size=st0[0].shape[-2:], mode="bilinear", align_corners=False)
        return self.patch_embed(torch.cat([self.stem_bn(f), *st0], 1))


class ParallelStarNet(nn.Module):
    def __init__(self, backbone: str, kind: str, num_classes: int, pretrained: bool):
        super().__init__()
        self.cnn = BackboneNet(backbone, "", num_classes, pretrained)
        self.gnn = StarGraphNet(kind, num_classes=num_classes)
        nn.init.zeros_(self.gnn.fc.weight)
        nn.init.zeros_(self.gnn.fc.bias)
        self.num_classes = num_classes
        self.num_features = self.cnn.num_features + self.gnn.num_features
        # get_classifier's view, kept out of the module tree so state_dict has one key per tensor
        self.__dict__["heads"] = nn.ModuleList([self.cnn.fc, self.gnn.fc])

    def get_classifier(self):
        return self.heads

    def forward(self, x):
        return self.cnn(x) + self.gnn(x)


HYBRID_MODELS = tuple(f"{p}_{b}_{k}" for p in ("hys", "hyp") for b in STEM_CUT for k in KINDS)


def _factory(cls, prefix: str, backbone: str, kind: str):
    def f(pretrained: bool = False, num_classes: int = 2, **kwargs) -> nn.Module:
        return cls(backbone, kind, num_classes, pretrained)
    f.__name__ = f"{prefix}_{backbone}_{kind}"
    return f


for _p, _cls in (("hys", SerialStarNet), ("hyp", ParallelStarNet)):
    for _b in STEM_CUT:
        for _k in KINDS:
            globals()[f"{_p}_{_b}_{_k}"] = register_model(_factory(_cls, _p, _b, _k))


# hys_<bb>_cellgnn48: hys_<bb>_cellgnn at width 48 -- about a quarter of the graph's MACs, the
# cost control of hys_<bb>_cellgnn_coarse (models/hybrid/coarse.py)
NARROW = 48
NARROW_MODELS = tuple(f"hys_{b}_cellgnn{NARROW}" for b in STEM_CUT)


def _narrow_factory(backbone: str):
    def f(pretrained: bool = False, num_classes: int = 2, **kwargs) -> nn.Module:
        return SerialStarNet(backbone, "cellgnn", num_classes, pretrained, width=NARROW)
    f.__name__ = f"hys_{backbone}_cellgnn{NARROW}"
    return f


for _b in STEM_CUT:
    globals()[f"hys_{_b}_cellgnn{NARROW}"] = register_model(_narrow_factory(_b))


# hys_<bb>_mlp: hys_<bb>_cellgnn with the message passing taken out and nothing else changed.
#
# Without it, the accuracy of hys_<bb>_cellgnn cannot be attributed to the star-graph network
# rather than to cutting the backbone at stride 8 and retraining the top. Everything the two
# models share is literally shared code: the same pretrained stem and its BatchNorm, the same
# level-0 embedding of the stem features with the block mean and std, the same coarser levels
# (children average-pooled, plus an embedding of the coarser block statistics), and the same
# readout (mean over each level's stars, the three levels concatenated). What is removed is the
# four StarLayers -- no messages between neighbouring stars, between a star and its parent, or
# across the faces -- so each star keeps its own embedding and the levels never talk. This is
# "pooling plus an MLP" on the stem features: the pooling is the star pyramid the graph would
# have run on.
#
# The removed layers hold 281k of the 296-322k parameters, so a plain linear classifier would
# make the control four times smaller than what it is a control for, and any gap could be read
# as capacity. The classifier is therefore an MLP whose width spends that budget: with 288
# readout features, a hidden width of 400 gives 279.6k head parameters against the 281.1k the
# layers held, matching every backbone's total within 0.5%. Message passing and MLP capacity
# are then the only difference between the two arms.
MLP_HIDDEN = 400
MLP_MODELS = tuple(f"hys_{b}_mlp" for b in STEM_CUT)


class SerialPoolNet(SerialStarNet):
    def __init__(self, backbone: str, num_classes: int, pretrained: bool,
                 hidden: int = MLP_HIDDEN, drop: float = 0.1):
        # gnn_noedge: stars and the hierarchy, no link features -- nothing reads edges here
        super().__init__(backbone, "gnn_noedge", num_classes, pretrained)
        self.layers = nn.ModuleList()
        # the graph models initialise this in their edge branch, which gnn_noedge skips
        nn.init.normal_(self.level_emb, std=0.02)
        self.fc = nn.Sequential(
            nn.Linear(self.num_features, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True),
            nn.Dropout(drop),
            nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True),
            nn.Dropout(drop),
            nn.Linear(hidden, num_classes),
        )

    def get_classifier(self):
        return self.fc[-1]


def _mlp_factory(backbone: str):
    def f(pretrained: bool = False, num_classes: int = 2, **kwargs) -> nn.Module:
        return SerialPoolNet(backbone, num_classes, pretrained)
    f.__name__ = f"hys_{backbone}_mlp"
    return f


for _b in STEM_CUT:
    globals()[f"hys_{_b}_mlp"] = register_model(_mlp_factory(_b))
