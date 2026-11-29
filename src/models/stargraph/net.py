"""Star-graph networks: graph neural networks on the constellation of an image, as timm entrypoints.

=== THE GRAPH ===

The image is read as a constellation (data_aug/constellation.py), built inside the model:

    stars   one node per s x s block, at scales s = 8, 16, 32 px -> levels of 28x28, 14x14, 7x7
            nodes on a 224 input (1029 nodes per image)
    links   h / v edges between neighbouring stars of the same level (a grid graph per level), and
            up edges from every star to its parent star one level coarser (a quadtree)

Initial features. A level-0 star: its 8x8 block's raw pixels (all channels; the whole image is in
these, so nothing is lost) and the block's per-channel mean and std. A coarser star: the mean of
its four children's embeddings plus an embedding of its own block mean and std. An edge: the
differences of the two stars' block means and stds -- the constellation's link values -- plus an
embedding of its type (h, v, up).

=== THE LAYERS ===

    star_gnn      GatedGCN (Bresson & Laurent 2017; Dwivedi et al. 2020 benchmark): nodes AND
                  edges carry learned features and both update every layer. Message to star i from
                  neighbour j, gated by the edge:
                      g_ij = sigmoid(C e_ij + D h_i + E h_j)
                      h_i <- h_i + ReLU(BN(U h_i + sum_j g_ij * V h_j / (sum_j g_ij + eps)))
                      e_ij <- e_ij + ReLU(BN(C e_ij + D h_i + D h_j))
                  A star's neighbours: up to 4 same-level stars, its parent, its 4 children, so
                  a few layers reach across the whole hierarchy.
    star_cellgnn  + 2-cells (CW networks, Bodnar et al. 2021): every square of 4 neighbouring stars
                  is a face; a face reads its 4 boundary links and 4 corner stars, and every link
                  receives from the (up to 2) faces it bounds before its update.
    star_hgnn     hyperbolic (HGCN, Chami et al. 2019): star embeddings live on the Poincare ball
                  of learned curvature c. Each layer works in the tangent space at the origin
                  (logmap0), the gate is also told the hyperbolic distance between the two stars
                  (-beta * d_c(x_i, x_j)), and the update goes back onto the ball as a Moebius
                  residual, x_i <- x_i (+)_c expmap0(clip(s_d delta_i)). Tangent vectors are
                  scaled by learnable s_t, s_d (init 0.1) and clipped to norm 2 before expmap0
                  (feature clipping, Guo et al. 2022). Without both, the initial embeddings (norm
                  ~6) all land on the boundary of the ball, where tanh saturates and the radial
                  gradient vanishes, and the model does not train (seen on BreastMNIST: chance). A tree embeds in hyperbolic space
                  with low distortion; the quadtree of stars is one.

Ablations of star_gnn (same layer, one part removed):
    star_gnn_noedge  no link features: the gate reads the two stars only, sigmoid(D h_i + E h_j),
                     and nothing is stored on or updated along the links
    star_gnn_flat    no hierarchy: no parent / child edges and no pooling of children into a
                     coarser star's initial features, so the three levels are three separate graphs
                     that meet only at the readout

Weights are shared across levels (one rule for every scale); BatchNorms are per level and type.
Readout: mean over the stars of each level (tangent features for star_hgnn), concatenated, then
dropout and a linear classifier. Trained from scratch -- there are no pretrained weights.

=== IMPLEMENTATION ===

The graph is regular, so it is stored as grids: node features (B, D, H, W) per level, h / v edge
features (B, D, H, W) with the edge from (m, n) to (m, n+1) / (m+1, n) at (m, n) (the last column
/ row masked), and up edges at the child's position. Neighbour gathers are shifts, parent /
children gathers are nearest up-sampling / pixel-unshuffle, linear maps are 1x1 convolutions.
Pure torch, no graph library. Input: the normalised image batch, (B, C, H, W), H and W multiples
of 32.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from timm.models import register_model
except ImportError:  # pragma: no cover
    from utility.registry import register_model

PATCH = 8
LEVELS = 3
KINDS = ("gnn", "cellgnn", "hgnn", "gnn_noedge", "gnn_flat")
EPS = 1e-6


# ---------------------------------------------------------------- grid-graph gathers

def shift(x: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
    """y[..., m, n] = x[..., m + dy, n + dx], zero outside the grid."""
    H, W = x.shape[-2:]
    x = F.pad(x, (max(-dx, 0), max(dx, 0), max(-dy, 0), max(dy, 0)))
    return x[..., max(dy, 0):max(dy, 0) + H, max(dx, 0):max(dx, 0) + W]


def children(x: torch.Tensor) -> torch.Tensor:
    """The four children of every parent: (B, D, H, W) -> (B, D, 4, H/2, W/2)."""
    B, D, H, W = x.shape
    return F.pixel_unshuffle(x, 2).view(B, D, 4, H // 2, W // 2)


def to_children(x: torch.Tensor) -> torch.Tensor:
    """Each parent's value at its four children's positions: (B, D, H, W) -> (B, D, 2H, 2W)."""
    return x.repeat_interleave(2, -2).repeat_interleave(2, -1)


def edge_masks(H: int, W: int, device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Valid h edges, v edges and faces of an H x W level, each (1, 1, H, W)."""
    m = torch.ones(1, 1, H, W, device=device)
    mh, mv, mf = m.clone(), m.clone(), m.clone()
    mh[..., :, -1] = 0
    mv[..., -1, :] = 0
    mf[..., :, -1] = 0
    mf[..., -1, :] = 0
    return mh, mv, mf


# ---------------------------------------------------------------- Poincare ball (curvature -c)

def _norm(x):
    return x.norm(dim=1, keepdim=True).clamp_min(EPS)


def expmap0(v, c):
    sc = c.sqrt()
    n = _norm(v)
    return torch.tanh(sc * n) * v / (sc * n)


def logmap0(y, c):
    sc = c.sqrt()
    n = _norm(y)
    return torch.atanh((sc * n).clamp(max=1 - 1e-5)) * y / (sc * n)


def mobius_add(x, y, c):
    xy = (x * y).sum(1, keepdim=True)
    x2, y2 = (x * x).sum(1, keepdim=True), (y * y).sum(1, keepdim=True)
    num = (1 + 2 * c * xy + c * y2) * x + (1 - c * x2) * y
    return num / (1 + 2 * c * xy + c * c * x2 * y2).clamp_min(EPS)


CLIP = 2.0     # tangent-norm cap before expmap0 (feature clipping, Guo et al. CVPR 2022)


def clip_tangent(v, r: float = CLIP):
    """v * min(1, r / |v|): keeps expmap0(v) at radius <= tanh(sqrt(c) r) / sqrt(c), away from the
    boundary, where tanh saturates, every star looks equally far and the radial gradient vanishes."""
    return v * (r / _norm(v)).clamp(max=1.0)


def project(x, c):
    """Keep x strictly inside the ball of radius 1 / sqrt(c)."""
    n = _norm(x)
    r = (1 - 1e-3) / c.sqrt()
    return torch.where(n > r, x / n * r, x)


def hdist(x, y, c):
    """Geodesic distance on the ball, (B, 1, H, W), in the closed form
    arccosh(1 + 2c|x - y|^2 / ((1 - c|x|^2)(1 - c|y|^2))) / sqrt(c) -- equal to
    2/sqrt(c) artanh(sqrt(c) |(-x) (+)_c y|) and far lighter on memory."""
    x2, y2 = (x * x).sum(1, keepdim=True), (y * y).sum(1, keepdim=True)
    z = 1 + 2 * c * ((x - y) ** 2).sum(1, keepdim=True) / ((1 - c * x2) * (1 - c * y2)).clamp_min(EPS)
    return torch.acosh(z.clamp_min(1 + 1e-5)) / c.sqrt()


# ---------------------------------------------------------------- the network

def _conv(d_in, d_out):
    return nn.Conv2d(d_in, d_out, 1)


class StarLayer(nn.Module):
    """One message-passing layer on the whole star hierarchy (all levels at once)."""

    def __init__(self, D: int, levels: int, cells: bool, hyperbolic: bool, drop: float,
                 update_edges: bool = True, edges: bool = True, hier: bool = True):
        super().__init__()
        self.Dn, self.E, self.U, self.V = (_conv(D, D) for _ in range(4))
        self.C = _conv(D, D) if edges else None          # gnn_noedge: gates from the stars only
        self.hier = hier                                  # gnn_flat: no parent / child messages
        update_edges = update_edges and edges
        self.cells, self.hyperbolic, self.levels = cells and update_edges, hyperbolic, levels
        self.update_edges = update_edges                 # the last layer's edges are never read
        self.bn_node = nn.ModuleList(nn.BatchNorm2d(D) for _ in range(levels))
        if update_edges:                                  # h and v per level, up below the top
            # index 3l + {0, 1, 2} = h, v, up of level l; gnn_flat has no up edges (Identity slots)
            self.bn_edge = nn.ModuleList(nn.BatchNorm2d(D) if hier or i % 3 != 2 else nn.Identity()
                                         for i in range(3 * levels - 1))
        if self.cells:
            self.Fe, self.Fn, self.G = _conv(D, D), _conv(D, D), _conv(D, D)
            self.bn_face = nn.ModuleList(nn.BatchNorm2d(D) for _ in range(levels))
        if hyperbolic:
            self.beta = nn.Parameter(torch.zeros(1, D, 1, 1))
        self.drop = nn.Dropout(drop)

    def forward(self, hs, eh, ev, eu, masks, xs=None, c=None):
        """hs: node features per level (tangent features at the origin for the hyperbolic layer);
        eh / ev / eu: edge features per level (eu[l] joins level l to l + 1, absent at the top);
        masks[l] = (mh, mv, mf); xs, c: the ball points of the stars and the curvature (hyperbolic
        only). Returns the node updates and the new edge features."""
        L = self.levels
        Uh = [self.U(h) for h in hs]
        Vh = [self.V(h) for h in hs]
        Dh = [self.Dn(h) for h in hs]
        Eh = [self.E(h) for h in hs]
        if self.C is not None:
            Ce_h = [self.C(e) for e in eh]
            Ce_v = [self.C(e) for e in ev]
            Ce_u = [self.C(e) for e in eu]
        else:                                             # no edge features: their term is 0
            Ce_h = Ce_v = [torch.zeros_like(d) for d in Dh]
            Ce_u = [torch.zeros_like(d) for d in Dh[:-1]]

        def gate(ce, di, ej, d=None):
            z = ce + di + ej
            if d is not None:
                b = F.softplus(self.beta)
                z = z - (b.unsqueeze(2) if z.dim() == 5 else b) * d
            return torch.sigmoid(z)

        new_h = []
        for l in range(L):
            mh, mv, _ = masks[l]
            num = torch.zeros_like(Vh[l])
            den = torch.zeros_like(Vh[l])
            # same-level neighbours: right, left, down, up
            for ce, dy, dx, m in ((Ce_h[l], 0, 1, mh), (shift(Ce_h[l], 0, -1), 0, -1, shift(mh, 0, -1)),
                                  (Ce_v[l], 1, 0, mv), (shift(Ce_v[l], -1, 0), -1, 0, shift(mv, -1, 0))):
                d = hdist(xs[l], shift(xs[l], dy, dx), c) if xs is not None else None
                g = gate(ce, Dh[l], shift(Eh[l], dy, dx), d) * m
                num = num + g * shift(Vh[l], dy, dx)
                den = den + g
            if self.hier and l + 1 < L:                     # parent
                d = hdist(xs[l], to_children(xs[l + 1]), c) if xs is not None else None
                g = gate(Ce_u[l], Dh[l], to_children(Eh[l + 1]), d)
                num = num + g * to_children(Vh[l + 1])
                den = den + g
            if self.hier and l > 0:                         # four children
                ce = children(Ce_u[l - 1])
                d = None
                if xs is not None:
                    d = hdist(to_children(xs[l]), xs[l - 1], c)
                    d = children(d)
                g = gate(ce, Dh[l].unsqueeze(2), children(Eh[l - 1]), d)
                num = num + (g * children(Vh[l - 1])).sum(2)
                den = den + g.sum(2)
            delta = self.drop(F.relu(self.bn_node[l](Uh[l] + num / (den + EPS))))
            new_h.append(delta)

        if not self.update_edges:
            return new_h, eh, ev, eu
        new_eh, new_ev, new_eu = [], [], []
        for l in range(L):
            mh, mv, mf = masks[l]
            ph = Ce_h[l] + Dh[l] + shift(Dh[l], 0, 1)
            pv = Ce_v[l] + Dh[l] + shift(Dh[l], 1, 0)
            if self.cells:                                  # faces: square (m, n)-(m+1, n+1)
                f = self.Fe(eh[l] + shift(eh[l], 1, 0) + ev[l] + shift(ev[l], 0, 1)) + \
                    self.Fn(hs[l] + shift(hs[l], 0, 1) + shift(hs[l], 1, 0) + shift(hs[l], 1, 1))
                f = F.relu(self.bn_face[l](f)) * mf
                Gf = self.G(f)
                ph = ph + Gf + shift(Gf, -1, 0)             # an h edge bounds the faces below and above
                pv = pv + Gf + shift(Gf, 0, -1)             # a v edge bounds the faces right and left
            new_eh.append(eh[l] + self.drop(F.relu(self.bn_edge[3 * l](ph))) * mh)
            new_ev.append(ev[l] + self.drop(F.relu(self.bn_edge[3 * l + 1](pv))) * mv)
            if self.hier and l + 1 < L:
                pu = Ce_u[l] + Dh[l] + to_children(Dh[l + 1])
                new_eu.append(eu[l] + self.drop(F.relu(self.bn_edge[3 * l + 2](pu))))
        return new_h, new_eh, new_ev, new_eu


class StarGraphNet(nn.Module):
    def __init__(self, kind: str = "gnn", num_classes: int = 2, in_chans: int = 3, width: int = 96,
                 depth: int = 4, drop: float = 0.1, drop_head: float = 0.2):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(kind)
        self.edges, self.hier = kind != "gnn_noedge", kind != "gnn_flat"
        self.kind, self.num_classes, self.levels = kind, num_classes, LEVELS
        self.hyperbolic = kind == "hgnn"
        D = width
        self.patch_embed = _conv(in_chans * PATCH * PATCH + 2 * in_chans, D)
        self.stat_embed = nn.ModuleList(_conv(2 * in_chans, D) for _ in range(LEVELS - 1))
        self.level_emb = nn.Parameter(torch.zeros(LEVELS, D))
        if self.edges:
            self.edge_embed = _conv(2 * in_chans, D)
            self.type_emb = nn.Parameter(torch.zeros(3, D))
            nn.init.normal_(self.level_emb, std=0.02)
        self.layers = nn.ModuleList(StarLayer(D, LEVELS, kind == "cellgnn", self.hyperbolic, drop,
                                              update_edges=i < depth - 1, edges=self.edges, hier=self.hier)
                                    for i in range(depth))
        if self.hyperbolic:
            self._c = nn.Parameter(torch.tensor(0.5413))    # softplus -> c = 1.0
            # tangent features have norm ~6 at init and every update ~7: scaled by 0.1 they land
            # around radius tanh(0.6) of the ball and keep their differences in norm
            self.t_scale = nn.Parameter(torch.tensor(0.1))
            self.d_scale = nn.Parameter(torch.tensor(0.1))
        self.num_features = D * LEVELS
        self.head_drop = nn.Dropout(drop_head)
        self.fc = nn.Linear(self.num_features, num_classes)

    @property
    def c(self):
        return F.softplus(self._c) + 1e-4

    def get_classifier(self):
        return self.fc

    # -------------------------------------------------- the constellation
    def stars(self, x):
        """Per level: block mean and std per channel, (B, 2C, H/s, W/s), s = 8, 16, 32."""
        out = []
        for l in range(LEVELS):
            s = PATCH * 2 ** l
            m = F.avg_pool2d(x, s)
            sd = (F.avg_pool2d(x * x, s) - m * m).clamp_min(0).add(EPS).sqrt()
            out.append((m, sd))
        return out

    def embed0(self, x, st0):
        """Level-0 star inputs: the raw 8x8 block and its per-channel mean and std, embedded.
        models/hybrid/net.py's serial hybrid replaces the raw block by pretrained CNN features."""
        return self.patch_embed(torch.cat([F.pixel_unshuffle(x, PATCH), *st0], 1))

    def build(self, x):
        H, W = x.shape[-2:]
        if H % (PATCH * 2 ** (LEVELS - 1)) or W % (PATCH * 2 ** (LEVELS - 1)):
            raise ValueError(f"star graph needs H, W multiples of {PATCH * 2 ** (LEVELS - 1)}, got {H}x{W}")
        st = self.stars(x)
        hs = [self.embed0(x, st[0]) + self.level_emb[0].view(1, -1, 1, 1)]
        for l in range(1, LEVELS):
            # gnn_flat: no information crosses levels, not even at initialisation
            pooled = F.avg_pool2d(hs[-1], 2) if self.hier else 0
            hs.append(pooled + self.stat_embed[l - 1](torch.cat(st[l], 1)) + self.level_emb[l].view(1, -1, 1, 1))
        masks = [edge_masks(*h.shape[-2:], x.device) for h in hs]
        eh, ev, eu = [], [], []
        for l in range(LEVELS if self.edges else 0):
            m, sd = st[l]
            mh, mv, _ = masks[l]
            eh.append((self.edge_embed(torch.cat([shift(m, 0, 1) - m, shift(sd, 0, 1) - sd], 1))
                       + self.type_emb[0].view(1, -1, 1, 1)) * mh)
            ev.append((self.edge_embed(torch.cat([shift(m, 1, 0) - m, shift(sd, 1, 0) - sd], 1))
                       + self.type_emb[1].view(1, -1, 1, 1)) * mv)
            if self.hier and l + 1 < LEVELS:
                pm, psd = st[l + 1]
                eu.append(self.edge_embed(torch.cat([to_children(pm) - m, to_children(psd) - sd], 1))
                          + self.type_emb[2].view(1, -1, 1, 1))
        return hs, eh, ev, eu, masks

    # -------------------------------------------------- message passing
    def forward_nodes(self, x, depth: int | None = None):
        """Node features per level after `depth` layers (tangent features for hgnn)."""
        hs, eh, ev, eu, masks = self.build(x)
        layers = self.layers if depth is None else self.layers[:depth]
        if not self.hyperbolic:
            for layer in layers:
                delta, eh, ev, eu = layer(hs, eh, ev, eu, masks)
                hs = [h + d for h, d in zip(hs, delta)]
            return hs
        c = self.c
        xs = [project(expmap0(clip_tangent(self.t_scale * h), c), c) for h in hs]
        for layer in layers:
            delta, eh, ev, eu = layer([logmap0(p, c) for p in xs], eh, ev, eu, masks, xs, c)
            xs = [project(mobius_add(p, expmap0(clip_tangent(self.d_scale * d), c), c), c)
                  for p, d in zip(xs, delta)]
        return [logmap0(p, c) for p in xs]

    def forward_features(self, x):
        return torch.cat([h.mean((2, 3)) for h in self.forward_nodes(x)], 1)

    def forward(self, x):
        return self.fc(self.head_drop(self.forward_features(x)))


STARGRAPH_MODELS = tuple(f"star_{k}" for k in KINDS)


def _factory(kind: str):
    def f(pretrained: bool = False, num_classes: int = 2, in_chans: int = 3, **kwargs) -> nn.Module:
        if pretrained:
            raise ValueError(f"star_{kind} has no pretrained weights; train with --no-pretrained")
        return StarGraphNet(kind, num_classes=num_classes, in_chans=in_chans)
    f.__name__ = f"star_{kind}"
    return f


for _k in KINDS:
    globals()[f"star_{_k}"] = register_model(_factory(_k))
