"""ImageNet-pretrained lightweight CNN backbones, as timm entrypoints.

Every backbone is cut to the same shape:

    body (pretrained)  ->  pooled feature vector  ->  fc (new, num_classes)

    sr_shf05   ShuffleNetV2 x0.5   conv1..conv5 + global mean            1024-d
    sr_sqz11   SqueezeNet 1.1      features + global avg pool + dropout   512-d
    sr_mnv3s   MobileNetV3-Small   features + pool + pretrained 576->1024 1024-d

Input variants, selected by name suffix:

    _in<C>          the first convolution takes C input bands (the constellation as CNN input);
                    the input goes through a BatchNorm first
    _inpt<n>x<per>  the constellation with the pretrained stem kept: n image channels of `per`
                    bands each, band 0 of every channel being the image itself. The image bands
                    go to the pretrained filters, the other bands to filters that start at zero,
                    so at step 0 the model equals the plain pretrained model.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torchvision.models as tvm

try:
    from timm.models import register_model
except ImportError:  # pragma: no cover
    from utility.registry import register_model


class _GlobalMean(nn.Module):
    def forward(self, x):
        return x.mean([2, 3])


def _shf05(pretrained: bool):
    m = tvm.shufflenet_v2_x0_5(weights=tvm.ShuffleNet_V2_X0_5_Weights.IMAGENET1K_V1 if pretrained else None)
    spatial = nn.Sequential(m.conv1, m.maxpool, m.stage2, m.stage3, m.stage4, m.conv5)
    return nn.Sequential(spatial, _GlobalMean()), m.conv1[0], m.fc.in_features, spatial, m.fc.in_features


def _sqz11(pretrained: bool):
    m = tvm.squeezenet1_1(weights=tvm.SqueezeNet1_1_Weights.IMAGENET1K_V1 if pretrained else None)
    body = nn.Sequential(m.features, nn.AdaptiveAvgPool2d(1), nn.Flatten(1), nn.Dropout(0.5))
    return body, m.features[0], m.classifier[1].in_channels, m.features, m.classifier[1].in_channels


def _mnv3s(pretrained: bool):
    m = tvm.mobilenet_v3_small(weights=tvm.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)
    body = nn.Sequential(m.features, m.avgpool, nn.Flatten(1), *list(m.classifier.children())[:-1])
    return body, m.features[0][0], m.classifier[-1].in_features, m.features, m.features[-1][0].out_channels


_BACKBONES = {"shf05": _shf05, "sqz11": _sqz11, "mnv3s": _mnv3s}
_VARIANTS = ("",)
# constellation input widths: 4J bands (const) or J (stars) per channel, J = 2..4, gray or RGB
IN_CHANS = (4, 16, 12, 48, 8, 24, 36, 2, 3, 6, 9)
_IN_VARIANTS = tuple(f"_in{c}" for c in IN_CHANS)
_INPT_VARIANTS = tuple(f"_inpt{n}x{p}" for n in (1, 3) for p in (8, 12, 16))
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def _swap_module(root: nn.Module, old: nn.Module, new: nn.Module) -> None:
    """Replace the submodule `old` of `root` by `new`, wherever it sits."""
    for parent in root.modules():
        for name, child in parent.named_children():
            if child is old:
                setattr(parent, name, new)
                return
    raise ValueError("module not found under root")


class PretrainedStemInput(nn.Module):
    """The input of an _inpt<n>x<per> model: n channels of `per` bands each, channel-major, band 0
    of every channel the [0, 1] image itself. The image bands are normalised exactly as the plain
    model's input (a gray one repeated to RGB, then the ImageNet mean/std) and go first, to the
    pretrained filters; every other band follows, standardised by a BatchNorm, to filters that
    start at zero."""

    def __init__(self, n: int, per: int):
        super().__init__()
        img = [c * per for c in range(n)]
        rest = [i for i in range(n * per) if i not in img]
        self.n = n
        self.register_buffer("img_idx", torch.tensor(img), persistent=False)
        self.register_buffer("rest_idx", torch.tensor(rest), persistent=False)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        self.bn = nn.BatchNorm2d(len(rest))
        self.out_channels = 3 + len(rest)

    def forward(self, x):
        img = x.index_select(1, self.img_idx)
        if self.n == 1:
            img = img.expand(-1, 3, -1, -1)
        return torch.cat([(img - self.mean) / self.std, self.bn(x.index_select(1, self.rest_idx))], 1)


class BackboneNet(nn.Module):
    def __init__(self, backbone: str, variant: str, num_classes: int, pretrained: bool):
        super().__init__()
        body, stem, feat_dim, spatial, spatial_dim = _BACKBONES[backbone](pretrained)
        self.inp = None
        if variant.startswith("_inpt"):
            n, per = (int(v) for v in variant[5:].split("x"))
            self.inp = PretrainedStemInput(n, per)
            new = nn.Conv2d(self.inp.out_channels, stem.out_channels, stem.kernel_size, stride=stem.stride,
                            padding=stem.padding, bias=stem.bias is not None)
            with torch.no_grad():
                new.weight.zero_()
                new.weight[:, :3] = stem.weight
                if stem.bias is not None:
                    new.bias.copy_(stem.bias)
            _swap_module(body, stem, new)
            stem = new
        elif variant.startswith("_in"):
            c_in = int(variant[3:])
            new = nn.Conv2d(c_in, stem.out_channels, stem.kernel_size, stride=stem.stride,
                            padding=stem.padding, bias=stem.bias is not None)
            _swap_module(body, stem, new)
            stem = new
            self.inp = nn.BatchNorm2d(c_in)
        self.body = body
        # a plain reference into body, kept out of the module tree so state_dict has one key per tensor
        self.__dict__["stem"] = stem
        self.num_classes = num_classes
        self.num_features = feat_dim
        self.variant = variant
        self.fc = nn.Linear(feat_dim, num_classes)

    def get_classifier(self):
        return self.fc

    def forward_features(self, x):
        if self.inp is not None:
            x = self.inp(x)
        return self.body(x)

    def forward(self, x):
        return self.fc(self.forward_features(x))


BACKBONE_MODELS = tuple(f"sr_{b}{v}" for b in _BACKBONES for v in _VARIANTS + _IN_VARIANTS + _INPT_VARIANTS)


def _factory(backbone: str, variant: str):
    def f(pretrained: bool = False, num_classes: int = 2, **kwargs) -> nn.Module:
        return BackboneNet(backbone, variant, num_classes, pretrained)
    f.__name__ = f"sr_{backbone}{variant}"
    return f


for _b in _BACKBONES:
    for _v in _VARIANTS + _IN_VARIANTS + _INPT_VARIANTS:
        globals()[f"sr_{_b}{_v}"] = register_model(_factory(_b, _v))
