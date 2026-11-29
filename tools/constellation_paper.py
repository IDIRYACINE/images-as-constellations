#!/usr/bin/env python3
"""LaTeX tables and figures of the constellation paper, from the run folders.

Called by ./constellation_fullpaper.sh build (which the paper's build.sh runs); the launcher passes
the arm lists, so they live in one place. Reads

    <root>/<ds>/<ds>_sr_<bb>_<arm>_s<seed>_test/summary.csv     CNN arms (constellation.sh)
    <root>/<ds>/<ds>_star_<model>_s<seed>_test/summary.csv     star-graph nets (stargraph.sh)
    <root>/<ds>/<ds>_<hys|hyp>_<bb>_<kind>[_scratch]_s<seed>_test/summary.csv   hybrids (hybrid.sh)

(the test split of the best-on-val checkpoint) and writes into the paper folder:

  tables/datasets.tex      classes and images per split, imbalance ratio
  tables/pretrained.tex    pretrained regime: AUC and BAcc, arm x backbone, per dataset
  tables/scratch.tex       from-scratch regime: the same
  tables/ablation.tex      from scratch: each arm minus none_scratch, paired by backbone and seed
  tables/factorial.tex     the 2 x 3 factorial: star type {box, Poisson} x links {none, hvd, hv+up}
  tables/gap.tex           how much of the pretraining gap the encoding closes
  tables/pt.tex            pretrained regime: each arm minus none, paired
  tables/graph.tex         every star-graph net (no backbone): AUC, BAcc, retina kappa, parameters and MACs;
                           the only table they appear in besides confirm.tex
  tables/hybrid.tex        pretrained CNN + star graph (serial, parallel) against the pretrained and the
                           scratch plain image, and each hybrid minus none, paired
  tables/per_backbone.tex  the same hybrids per backbone on every task (development + confirmation):
                           AUC and BAcc, bold where a hybrid is level with or above its plain backbone
  tables/qwk.tex           the retina task: quadratic weighted kappa (the DR-challenge metric), every CNN arm
  tables/cost.tex          parameters and MACs at 224 x 224 x 3 of every CNN arm and hybrid

The best value of each column (per block) is in bold; in delta tables only a gain is.
  tables/confirm.tex       the confirmation arms (--confirm-*) on the development AND confirmation datasets:
                           AUC, BAcc and the paired deltas each claim rests on

--datasets are the tasks reported in the full grid (every table above but confirm.tex covers them);
--confirm-datasets are optional tasks reported only by confirm.tex. All selected tasks must have data
directories passed through --data.
  assets/samples.pdf, assets/class_distribution.pdf   (tools/table_utils.py)
  assets/constellation.pdf the bands of one image: box and hyperbolic constellation, 3 scales
  assets/ablation.pdf      the from-scratch deltas with their spread, one panel per dataset
  assets/size.pdf          test AUC against parameters, development + confirmation datasets

Every number is a mean over what exists; a missing run leaves "--" and is counted in a comment at
the top of its table, never silently dropped.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from constellation_table import read_run  # noqa: E402  (adds "qwk" from the saved predictions)
import table_utils  # noqa: E402
from table_utils import COLORS, DASH, DS_NAME, dataset_outputs, mean_sd, pct, tt  # noqa: E402


def write_table(*args, tight=False, **kwargs):
    """tight: scriptsize and 2pt columns, for the tables that bold digits push past the margin."""
    kwargs.setdefault("source", "tools/constellation_paper.py -- do not edit; rerun ./constellation_fullpaper.sh build")
    table_utils.write_table(*args, **kwargs)
    if tight:
        with open(args[0]) as f:
            t = f.read()
        t = t.replace("\\footnotesize\n", "\\scriptsize\n", 1)
        t = re.sub(r"\\setlength\{\\tabcolsep\}\{\d+pt\}", r"\\setlength{\\tabcolsep}{2pt}", t, count=1)
        with open(args[0], "w") as f:
            f.write(t)

FACTORIAL = {("box", "none"): "stars", ("box", "hvd"): "const", ("box", "hvup"): "uconst",
             ("Poisson", "none"): "hstars", ("Poisson", "hvd"): "pconst", ("Poisson", "hvup"): "hconst"}
LINK_NAME = {"none": "none", "hvd": "$hvd$", "hvup": r"$hv{\uparrow}$"}
INK, MUTED, GRID = "#1f1f1c", "#8a8a85", "#e4e4e0"


class Runs:
    def __init__(self, root, backbones, seeds):
        self.root, self.backbones, self.seeds = root, backbones, seeds
        self.missing, self._cache = set(), {}

    def _read(self, name, ds):
        p = os.path.join(self.root, ds, name + "_test")
        if p not in self._cache:
            self._cache[p] = read_run(p)
        if self._cache[p] is None:                        # every table that asks counts it
            self.missing.add(name)
        return self._cache[p]

    def rec(self, ds, bb, arm, seed):
        if arm.startswith(("hys_", "hyp_")):              # hybrid.sh names the backbone after the prefix
            return self._read(f"{ds}_{arm[:3]}_{bb}_{arm[4:]}_s{seed}", ds)
        return self._read(f"{ds}_sr_{bb}_{arm}_s{seed}", ds)

    def grec(self, ds, model, seed):
        return self._read(f"{ds}_star_{model}_s{seed}", ds)

    def values(self, ds, arm, key="auc", bb=None):
        return [r[key] for b in ([bb] if bb else self.backbones) for s in self.seeds
                if (r := self.rec(ds, b, arm, s)) is not None and key in r]

    def gvalues(self, ds, model, key="auc"):
        return [r[key] for s in self.seeds if (r := self.grec(ds, model, s)) is not None and key in r]

    def delta(self, ds, arm, ref, key="auc"):
        """arm minus ref, paired by backbone and seed, over the pairs that exist."""
        d = []
        for b in self.backbones:
            for s in self.seeds:
                r, q = self.rec(ds, b, arm, s), self.rec(ds, b, ref, s)
                if r is not None and q is not None:
                    d.append(r[key] - q[key])
        return d

    def note(self):
        n = len(self.missing)
        self.missing.clear()
        return f"{n} runs missing" if n else None


def wins(d):
    return DASH if not d else f"{sum(x > 0 for x in d)}/{len(d)}"


def _num(cell):
    m = re.match(r"([+-]?\d+(?:\.\d+)?)", cell)
    return float(m.group(1)) if m else None


def bold_best(rows, cols, lower=False, positive=False):
    """bold the best printed value of each entry of cols (a column index, or a tuple of indices pooled
    into one), separately in each block of list rows: a string row (a group title, a rule) ends a block.
    Ties at the printed precision are all bold; positive: only a gain over the reference counts."""
    blocks, cur = [], []
    for r in rows:
        if isinstance(r, str):
            blocks.append(cur); cur = []
        else:
            cur.append(r)
    blocks.append(cur)
    for block in blocks:
        for c in cols:
            cells = [(r, i) for r in block for i in (c if isinstance(c, tuple) else (c,))
                     if i < len(r) and _num(r[i]) is not None]
            if len(cells) < 2 and not positive:
                continue
            best = (min if lower else max)(_num(r[i]) for r, i in cells) if cells else None
            if best is None or (positive and best <= 0):
                continue
            for r, i in cells:
                if _num(r[i]) == best:                      # the mean only: bold \pm std overflows
                    r[i] = re.sub(r"^([+-]?\d+(?:\.\d+)?)", r"\\textbf{\1}", r[i], count=1)
    return rows


def block_title(ds, ncols):
    return rf"\multicolumn{{{ncols}}}{{l}}{{\emph{{{DS_NAME.get(ds, ds)}}}}} \\"


def grid_table(path, runs, a, arms, caption, label):
    """arm x backbone, AUC and BAcc, one block per dataset."""
    rows = []
    for ds in a.datasets:
        rows.append(block_title(ds, 1 + 2 * len(a.backbones)))
        for arm in arms:
            rows.append([tt(arm)] + [pct(*mean_sd(runs.values(ds, arm, key, bb=bb)))
                                     for bb in a.backbones for key in ("auc", "bacc")])
    bold_best(rows, range(1, 1 + 2 * len(a.backbones)))
    hdr = [" & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{\texttt{{{b}}}}}" for b in a.backbones) + r" \\",
           "Arm" + " & AUC & BAcc" * len(a.backbones) + r" \\"]
    write_table(path, caption, label, "l" + "rr" * len(a.backbones), hdr, rows, runs.note())


def per_backbone_table(path, runs, a, arms, ref, caption, label):
    """one block per backbone, one row per arm, columns = every task (development + confirmation) x
    {AUC, BAcc}: the per-backbone detail behind the backbone-averaged rows of tables/hybrid.tex.
    Bold: an arm cell at least as high, at the printed precision, as the ref cell of the same
    backbone and task; a superscript marks a cell averaged over fewer seeds than the full set."""
    dss = list(dict.fromkeys(a.datasets + a.confirm_datasets))
    ncol = 1 + 2 * len(dss)

    def cell(bb, arm, ds, key):
        v = runs.values(ds, arm, key, bb=bb)
        s = pct(*mean_sd(v))
        return s + rf"$^{{{len(v)}}}$" if 0 < len(v) < len(a.seeds) else s
    rows = []
    for bb in a.backbones:
        base = {(ds, key): cell(bb, ref, ds, key) for ds in dss for key in ("auc", "bacc")}
        rows.append(rf"\multicolumn{{{ncol}}}{{l}}{{\emph{{\texttt{{{bb}}}}}}} \\")
        for arm in arms:
            cells = [tt(arm)]
            for ds in dss:
                for key in ("auc", "bacc"):
                    c, b = cell(bb, arm, ds, key), base[(ds, key)]
                    if arm != ref and _num(c) is not None and _num(b) is not None and _num(c) >= _num(b):
                        c = re.sub(r"^([+-]?\d+(?:\.\d+)?)", r"\\textbf{\1}", c, count=1)   # the mean only
                    cells.append(c)
            rows.append(cells)
    two = lambda n: rf"\begin{{tabular}}[b]{{@{{}}c@{{}}}}{n[:-5]}\\ MNIST\end{{tabular}}" if n.endswith("MNIST") else n
    hdr = [" & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{two(DS_NAME.get(ds, ds))}}}" for ds in dss) + r" \\",
           "Arm" + " & AUC & BAcc" * len(dss) + r" \\"]
    write_table(path, caption, label, "l" + "rr" * len(dss), hdr, rows, runs.note(), tight=True)


def delta_table(path, runs, a, groups, ref, caption, label, strip=""):
    """rows: arms (grouped), cols per dataset: AUC delta mean±sd and wins/pairs, BAcc delta."""
    rows = []
    for title, arms in groups:
        arms = [x for x in arms if x != ref]
        if not arms:
            continue
        rows.append(rf"\multicolumn{{{1 + 3 * len(a.datasets)}}}{{l}}{{\emph{{{title}}}}} \\")
        for arm in arms:
            cells = [tt(arm[:-len(strip)] if strip and arm.endswith(strip) else arm)]
            for ds in a.datasets:
                d = runs.delta(ds, arm, ref)
                cells += [pct(*mean_sd(d), signed=True), wins(d),
                          pct(mean_sd(runs.delta(ds, arm, ref, "bacc"))[0], signed=True)]
            rows.append(cells)
    bold_best(rows, [c for i in range(len(a.datasets)) for c in (1 + 3 * i, 3 + 3 * i)], positive=True)
    hdr = [" & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{DS_NAME.get(ds, ds)}}}" for ds in a.datasets) + r" \\",
           "Arm" + r" & $\Delta$AUC & wins & $\Delta$BAcc" * len(a.datasets) + r" \\"]
    write_table(path, caption, label, "l" + "rrr" * len(a.datasets), hdr, rows, runs.note(), tight=True)


# ---------------------------------------------------------------- confirmation
def confirm_table(path, runs, a, nsd):
    """the confirmation arms on every dataset (development + confirmation): rows = arms, one column per
    dataset; an AUC block, a BAcc block, then the paired AUC deltas the claims rest on."""
    dss = list(dict.fromkeys(a.datasets + a.confirm_datasets))
    cnn = a.confirm_pretrained_arms + a.confirm_scratch_arms + a.confirm_hybrid
    cnn_row = lambda x: (tt(x) + "$^\\ast$", lambda ds, key: runs.values(ds, x, key))
    groups = [("ImageNet-pretrained CNN", [cnn_row(x) for x in a.confirm_pretrained_arms]),
              ("CNN from scratch", [cnn_row(x) for x in a.confirm_scratch_arms]),
              ("Star-graph network (no backbone)",
               [(tt(f"star_{g}"), lambda ds, key, g=g: runs.gvalues(ds, g, key)) for g in a.confirm_graph]),
              ("Pretrained CNN + star graph", [cnn_row(x) for x in a.confirm_hybrid])]
    groups = [(t, g) for t, g in groups if g]
    ncol = 1 + len(dss)
    rows = []
    for key, name in (("auc", "AUC"), ("bacc", "Balanced accuracy")):
        rows.append(rf"\multicolumn{{{ncol}}}{{l}}{{\textbf{{{name}}}}} \\")
        block = [[label] + [pct(*mean_sd(get(ds, key))) for ds in dss] for _, g in groups for label, get in g]
        bold_best(block, range(1, ncol))                       # best over every model, not per group
        for title, g in groups:
            rows.append(rf"\multicolumn{{{ncol}}}{{l}}{{\emph{{{title}}}}} \\")
            rows += block[:len(g)]
            block = block[len(g):]
    pairs = [(x, "none") for x in a.confirm_pretrained_arms + a.confirm_hybrid
             if x != "none" and not x.endswith("_scratch")]
    pairs += [(x, "none_scratch") for x in a.confirm_scratch_arms + a.confirm_hybrid
              if x != "none_scratch" and x.endswith("_scratch")]
    if "stars_scratch" in a.confirm_scratch_arms and "hconst_scratch" in a.confirm_scratch_arms:
        pairs.append(("hconst_scratch", "stars_scratch"))     # what the links add over the stars
    for h in a.confirm_hybrid:                                # the pretrained stem vs a random one
        if not h.endswith("_scratch") and h + "_scratch" in a.confirm_hybrid:
            pairs.append((h, h + "_scratch"))
    if "hys_mlp" in a.confirm_hybrid:                         # message passing vs a matched plain head
        pairs = [(x, r) for x, r in pairs if x != "hys_mlp"]
        pairs += [(h, "hys_mlp") for h in ("hys_cellgnn", "hys_cellgnn_coarse") if h in a.confirm_hybrid]
    pairs = [(x, r) for x, r in pairs if r in cnn]
    if pairs:
        rows.append(r"\midrule")
        rows.append(rf"\multicolumn{{{ncol}}}{{l}}{{\emph{{Paired by backbone and seed: $\Delta$AUC (wins)}}}} \\")
        def cell(d):                                        # bold: a gain in at least 4 of 5 pairs
            m = pct(mean_sd(d)[0], signed=True)
            good = d and np.mean(d) > 0 and sum(x > 0 for x in d) >= 0.8 * len(d)
            return (rf"\textbf{{{m}}}" if good else m) + f" ({wins(d)})"
        for x, r in pairs:                                  # two-line label: one line overflows the page
            rows.append([rf"\begin{{tabular}}[t]{{@{{}}l@{{}}}}{tt(x)} $-$\\ \quad {tt(r)}\end{{tabular}}"] +
                        [cell(runs.delta(ds, x, r)) for ds in dss])
    two = lambda n: rf"\begin{{tabular}}[b]{{@{{}}c@{{}}}}{n[:-5]}\\ MNIST\end{{tabular}}" if n.endswith("MNIST") else n
    hdr = ["Model" + "".join(f" & {two(DS_NAME.get(ds, ds))}" for ds in dss) + r" \\"]   # one line overflows
    write_table(path,
                f"The selected confirmation arms across all five tasks "
                f"({', '.join(DS_NAME.get(d, d) for d in dss)}): test "
                f"AUC and balanced accuracy (\\%), mean$\\pm$std over {nsd}, best per task in bold; then "
                f"paired deltas in percentage points, in bold where the first model is ahead in at least 80\\% "
                f"of the pairs. $^\\ast$Mean over the backbones and seeds.",
                "tab:confirm", "l" + "r" * len(dss), hdr, rows, runs.note())


# ---------------------------------------------------------------- cost
def count_cost(model, x):
    import torch
    import torch.nn as nn
    macs = [0]

    def hook(m, inp, out):
        if isinstance(m, nn.Conv2d):
            macs[0] += out.numel() // out.shape[0] * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]
        elif isinstance(m, nn.Linear):
            macs[0] += m.in_features * m.out_features
    hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    with torch.no_grad():
        model.eval()(x)
    for h in hs:
        h.remove()
    return sum(p.numel() for p in model.parameters()), macs[0]


def cost_table(path, a):
    import torch
    import models.backbones.net  # noqa: F401
    from timm.models import create_model
    # widths for an RGB task (retina, derma); BreastMNIST is gray, a third of the stem input.
    # (arms, model suffix, input channels); arms sharing a row build the same network
    variants = [(["none", "logpolar"], "", 3), (["haar"], "_in12", 12), (["stars", "hstars"], "_in9", 9),
                (["const", "uconst", "pconst", "hconst"], "_in36", 36), (["hconst2"], "_in24", 24),
                (["hconst4"], "_in48", 48), (["const_pt", "hconst_pt"], "_inpt3x12", 36)]
    nb = len(a.backbones)
    rows = [rf"\multicolumn{{{2 + 2 * nb}}}{{l}}{{\emph{{CNN on the plain or encoded image}}}} \\"]
    for arms, suf, C in variants:
        side = 112 if arms == ["haar"] else 224             # one Haar level halves the resolution
        cost = [count_cost(create_model(f"sr_{bb}{suf}", pretrained=False, num_classes=5),
                           torch.zeros(1, C, side, side)) for bb in a.backbones]
        rows.append([", ".join(tt(x) for x in arms), str(C)]
                    + [f"{n / 1e6:.2f}" for n, _ in cost] + [f"{m / 1e6:.0f}" for _, m in cost])
    import models.hybrid.net  # noqa: F401
    import models.hybrid.coarse  # noqa: F401  (hys_<bb>_cellgnn_coarse)
    rows.append(rf"\multicolumn{{{2 + 2 * nb}}}{{l}}{{\emph{{Pretrained CNN + star graph}}}} \\")
    for h in a.hybrid:
        if h.endswith("_scratch"):
            continue                                      # the same network as its pretrained arm
        cost = [count_cost(create_model(f"{h[:3]}_{bb}_{h[4:]}", pretrained=False, num_classes=5),
                           torch.zeros(1, 3, 224, 224)) for bb in a.backbones]
        rows.append([tt(h), "3"] + [f"{n / 1e6:.2f}" for n, _ in cost] + [f"{m / 1e6:.0f}" for _, m in cost])
    bbs = " & ".join(rf"\texttt{{{b}}}" for b in a.backbones)
    hdr = [rf" & & \multicolumn{{{nb}}}{{c}}{{Parameters (M)}} & \multicolumn{{{nb}}}{{c}}{{MACs (M)}} \\",
           rf"\cmidrule(lr){{3-{2 + nb}}}\cmidrule(lr){{{3 + nb}-{2 + 2 * nb}}}",
           rf"Arm & $C$ & {bbs} & {bbs} \\"]
    write_table(path, "Parameters and multiply-accumulates (MACs) of convolutions and linear layers at "
                "$224\\times224$ for an RGB task, 5 classes; $C$ = input channels. Arms on one row build the "
                "same network, and each \\texttt{\\_scratch} arm the same network as its pretrained "
                "counterpart. The input transforms add no parameters; element-wise operations and the FFT of "
                "the Poisson extension are not counted. The star-graph networks, which have no backbone, are "
                "in Table~\\ref{tab:graph}.",
                "tab:cost", "lc" + "r" * 2 * nb, hdr, rows)


def graph_cost(g):
    """parameters and MACs of one star-graph network, counted as in cost_table."""
    import torch
    import models.stargraph.net  # noqa: F401
    from timm.models import create_model
    return count_cost(create_model(f"star_{g}", pretrained=False, num_classes=5), torch.zeros(1, 3, 224, 224))


# ---------------------------------------------------------------- figures
def constellation_figure(path, data, plt):
    """The bands of one training image: rows = scales 1, 2, 4 px; columns = the box constellation
    (star, h, v, d) then the hyperbolic one (star, h, v, up). Gray image (mean over channels)."""
    import torch
    from PIL import Image
    from data_aug.constellation import ConstellationTransform
    ds = next((d for d in ("retina", "derma", "breast") if os.path.isdir(os.path.join(data.get(d, ""), "train"))), None)
    if ds is None:
        return
    root = os.path.join(data[ds], "train")
    cls = sorted(e.name for e in os.scandir(root) if e.is_dir())[0]
    f = sorted(os.listdir(os.path.join(root, cls)))[0]
    img = np.asarray(Image.open(os.path.join(root, cls, f)).convert("L"), dtype=np.float32) / 255.0
    x = torch.from_numpy(img)[None, None]
    box = ConstellationTransform("const", 3).encode(x)[0].numpy()
    hyp = ConstellationTransform("hconst", 3).encode(x)[0].numpy()
    names = ["star", "h", "v", "d", "star", "h", "v", "up"]
    fig, ax = plt.subplots(3, 8, figsize=(8.0, 3.3))
    for r in range(3):
        for c in range(8):
            band = (box if c < 4 else hyp)[4 * r + c % 4]
            axc = ax[r, c]
            if c % 4 == 0:                                 # stars: intensity, one-hue sequential
                axc.imshow(band, cmap="gray", vmin=0, vmax=1)
            else:                                          # links: signed, diverging, neutral at 0
                v = float(np.percentile(np.abs(band), 99)) or 1e-6
                axc.imshow(band, cmap="RdBu_r", vmin=-v, vmax=v)
            axc.set_xticks([]); axc.set_yticks([])
            for sp in axc.spines.values():
                sp.set_visible(False)
            if r == 0:
                axc.set_title(names[c], fontsize=7, color=INK)
        ax[r, 0].set_ylabel(f"s = {2 ** r}", fontsize=7, color=INK)
    fig.text(0.29, 1.0, "box constellation (const)", ha="center", fontsize=8, color=INK)
    fig.text(0.74, 1.0, "hyperbolic constellation (hconst)", ha="center", fontsize=8, color=INK)
    fig.tight_layout(pad=0.2)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def ablation_figure(path, runs, a, arms, ref, plt):
    """one panel per dataset: each arm's test AUC minus ref, paired, mean with ±1 sd; one series,
    so one hue and no legend -- the arms are labelled on the y axis."""
    arms = [x for x in arms if x != ref]
    fig, ax = plt.subplots(1, len(a.datasets), figsize=(2.5 * len(a.datasets), 0.28 * len(arms) + 0.9),
                           squeeze=False, sharey=True)
    y = np.arange(len(arms))[::-1]
    for i, ds in enumerate(a.datasets):
        axi = ax[0, i]
        for yy, arm in zip(y, arms):
            d = runs.delta(ds, arm, ref)
            if not d:
                continue
            m, sd = 100 * np.mean(d), 100 * np.std(d)
            axi.errorbar(m, yy, xerr=sd, fmt="o", color=COLORS[0], ecolor=COLORS[0], elinewidth=1.5,
                         markersize=4, capsize=0)
        axi.axvline(0, color=MUTED, linewidth=0.8)
        axi.set_title(DS_NAME.get(ds, ds), fontsize=8, color=INK)
        axi.tick_params(labelsize=6, colors=INK)
        axi.grid(axis="x", color=GRID, linewidth=0.5); axi.set_axisbelow(True)
        for s in ("top", "right", "left"):
            axi.spines[s].set_visible(False)
        axi.set_xlabel(f"test AUC minus {ref} (pp)", fontsize=6, color=INK)
    ax[0, 0].set_yticks(y)
    ax[0, 0].set_yticklabels(arms, fontsize=6)
    runs.missing.clear()
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def model_params(name):
    import models.hybrid.net  # noqa: F401
    import models.backbones.net  # noqa: F401
    import models.stargraph.net  # noqa: F401
    from timm.models import create_model
    return sum(p.numel() for p in create_model(name, pretrained=False, num_classes=5).parameters()) / 1e6


def size_figure(path, runs, a, plt):
    """one panel per dataset (development + confirmation): test AUC against parameters (log), mean ±1 sd
    over seeds. The plain image on each backbone, pretrained and from scratch, the cellular star graph and
    the serial hybrid on each backbone -- the models every dataset ran. Params as in tables/cost.tex."""
    dss = list(dict.fromkeys(a.datasets + a.confirm_datasets))
    hy = next((h for h in a.hybrid if h.startswith("hys_") and not h.endswith("_scratch")), None)
    g = "cellgnn" if "cellgnn" in a.graph else None
    series = [("CNN, plain image, pretrained", COLORS[0], "o", True,
               [(model_params(f"sr_{bb}"), bb, lambda ds, bb=bb: runs.values(ds, "none", bb=bb)) for bb in a.backbones]),
              ("CNN, plain image, from scratch", MUTED, "o", False,
               [(model_params(f"sr_{bb}"), bb, lambda ds, bb=bb: runs.values(ds, "none_scratch", bb=bb))
                for bb in a.backbones])]
    if g:
        series.append((f"star graph ({g})", COLORS[2], "^", True,
                       [(model_params(f"star_{g}"), "", lambda ds: runs.gvalues(ds, g))]))
    if hy:
        series.append(("serial hybrid, pretrained stem", COLORS[1], "s", True,
                       [(model_params(f"hys_{bb}_{hy[4:]}"), bb, lambda ds, bb=bb: runs.values(ds, hy, bb=bb))
                        for bb in a.backbones]))
    fig, ax = plt.subplots(1, len(dss), figsize=(2.2 * len(dss), 2.3), squeeze=False)
    for i, ds in enumerate(dss):
        axi = ax[0, i]
        for name, color, marker, filled, pts in series:
            for x, bb, get in pts:
                v = get(ds)
                if not v:
                    continue
                m, sd = 100 * np.mean(v), 100 * np.std(v)
                axi.errorbar(x, m, yerr=sd, fmt=marker, color=color, ecolor=color, elinewidth=1, markersize=4,
                             capsize=0, markerfacecolor=color if filled else "white",
                             label=name if i == 0 and bb in ("", a.backbones[0]) else None)
                if color == COLORS[0]:                     # name the backbone once, beside its pretrained point
                    axi.annotate(bb, (x, m), xytext=(4, -2), textcoords="offset points", fontsize=5, color=INK)
        axi.set_xscale("log")
        axi.set_xticks([0.3, 0.5, 1.0, 1.5]); axi.set_xticklabels(["0.3", "0.5", "1", "1.5"])
        axi.minorticks_off()
        axi.set_title(DS_NAME.get(ds, ds), fontsize=8, color=INK)
        axi.tick_params(labelsize=6, colors=INK)
        axi.grid(color=GRID, linewidth=0.5); axi.set_axisbelow(True)
        for s in ("top", "right"):
            axi.spines[s].set_visible(False)
        axi.set_xlabel("parameters (M)", fontsize=6, color=INK)
    ax[0, 0].set_ylabel("test AUC (%)", fontsize=6, color=INK)
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="lower center", ncol=len(series), fontsize=6,
               frameon=False, bbox_to_anchor=(0.5, -0.02))
    runs.missing.clear()
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="the paper folder")
    ap.add_argument("--root", default="output/train/constellation")
    ap.add_argument("--datasets", required=True)
    ap.add_argument("--data", nargs="*", default=[], help="ds=path pairs")
    ap.add_argument("--backbones", required=True)
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--pretrained-arms", required=True)
    ap.add_argument("--scratch-arms", required=True)
    ap.add_argument("--graph", required=True)
    ap.add_argument("--hybrid", default="", help="hybrid.sh arms (hys_<kind>, hys_<kind>_scratch, hyp_<kind>)")
    ap.add_argument("--confirm-datasets", default="", help="additional tasks with selected confirmation arms")
    ap.add_argument("--confirm-pretrained-arms", default="")
    ap.add_argument("--confirm-scratch-arms", default="")
    ap.add_argument("--confirm-graph", default="")
    ap.add_argument("--confirm-hybrid", default="")
    ap.add_argument("--no-cost", action="store_true")
    a = ap.parse_args()
    for k in ("datasets", "backbones", "seeds", "pretrained_arms", "scratch_arms", "graph", "hybrid",
              "confirm_datasets", "confirm_pretrained_arms", "confirm_scratch_arms", "confirm_graph", "confirm_hybrid"):
        setattr(a, k, getattr(a, k).split())
    data = dict(x.split("=", 1) for x in a.data)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tdir, adir = os.path.join(a.out, "tables"), os.path.join(a.out, "assets")
    os.makedirs(tdir, exist_ok=True); os.makedirs(adir, exist_ok=True)
    runs = Runs(a.root, a.backbones, a.seeds)
    nsd = f"{len(a.seeds)} seeds ({', '.join(a.seeds)})"
    pre, scr = a.pretrained_arms, a.scratch_arms

    dataset_outputs(SimpleNamespace(datasets=list(dict.fromkeys(a.datasets + a.confirm_datasets))), data, tdir, adir, plt)

    grid_table(os.path.join(tdir, "pretrained.tex"), runs, a, pre,
               f"ImageNet-pretrained backbones: test AUC and balanced accuracy (\\%), mean$\\pm$std over {nsd}; "
               f"best arm per backbone and task in bold.", "tab:pretrained")
    grid_table(os.path.join(tdir, "scratch.tex"), runs, a, scr,
               f"Trained from scratch (no pretraining anywhere): test AUC and balanced accuracy (\\%), "
               f"mean$\\pm$std over {nsd}; best arm per backbone and task in bold.", "tab:scratch")

    ref_s = "none_scratch"
    groups = [("Star type $\\times$ links (3 scales)",
               [FACTORIAL[(t, l)] + "_scratch" for t in ("box", "Poisson") for l in ("none", "hvd", "hvup")]),
              ("Number of scales (hyperbolic constellation)", ["hconst2_scratch", "hconst_scratch", "hconst4_scratch"]),
              ("Other encodings", ["haar_scratch", "logpolar_scratch"])]
    groups = [(t, [x for x in g if x in scr]) for t, g in groups]
    delta_table(os.path.join(tdir, "ablation.tex"), runs, a, groups, ref_s,
                f"From scratch: each arm minus \\texttt{{none\\_scratch}} on the test split, percentage points, "
                f"paired by backbone and seed; mean$\\pm$std over the pairs, and the pairs where the arm is ahead. "
                f"Every arm is trained from scratch (suffix \\texttt{{\\_scratch}} omitted). Bold: the largest gain in "
                f"each group.",
                "tab:ablation", strip="_scratch")

    # factorial: mean AUC delta over datasets and pairs, plus per dataset
    rows = []
    for t in ("box", "Poisson"):
        cells = [f"{t} stars"]
        for ds in a.datasets:
            for l in ("none", "hvd", "hvup"):
                arm = FACTORIAL[(t, l)] + "_scratch"
                cells.append(pct(mean_sd(runs.delta(ds, arm, ref_s))[0], signed=True) if arm in scr else DASH)
        rows.append(cells)
    bold_best(rows, [tuple(range(1 + 3 * i, 4 + 3 * i)) for i in range(len(a.datasets))], positive=True)
    hdr = [" & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{DS_NAME.get(ds, ds)}}}" for ds in a.datasets) + r" \\",
           "Stars" + "".join(" & " + " & ".join(LINK_NAME[l] for l in ("none", "hvd", "hvup")) for _ in a.datasets)
           + r" \\"]
    write_table(os.path.join(tdir, "factorial.tex"),
                "The factorial, from scratch: star type (box mean or hyperbolic Poisson extension) $\\times$ links "
                "(none; $hvd$ = horizontal, vertical, diagonal; $hv{\\uparrow}$ = horizontal, vertical, up to the parent). "
                "Test AUC minus "
                "\\texttt{none\\_scratch}, percentage points, paired by backbone and seed; the largest gain per task in bold.",
                "tab:factorial", "l" + "rrr" * len(a.datasets), hdr, rows, runs.note())

    # how much of the pretraining gap the hyperbolic constellation closes
    rows = []
    for ds in a.datasets:
        for bb in a.backbones:
            p, n, h = (mean_sd(runs.values(ds, arm, bb=bb))[0] for arm in ("none", "none_scratch", "hconst_scratch"))
            closed = DASH if None in (p, n, h) or abs(p - n) < 1e-9 else f"{100 * (h - n) / (p - n):.0f}\\%"
            rows.append([DS_NAME.get(ds, ds), rf"\texttt{{{bb}}}", pct(p), pct(n), pct(h), closed])
    write_table(os.path.join(tdir, "gap.tex"),
                "The pretraining gap: test AUC of the plain image with ImageNet weights, from scratch, and the "
                "hyperbolic constellation from scratch; closed = (hconst\\_scratch $-$ none\\_scratch) / "
                "(none $-$ none\\_scratch).", "tab:gap", "llrrrr",
                [r"Dataset & Backbone & \texttt{none} & \texttt{none\_scratch} & \texttt{hconst\_scratch} & closed \\"],
                rows, runs.note())

    delta_table(os.path.join(tdir, "pt.tex"), runs, a,
                [("Fresh first convolution", [x for x in pre if not x.endswith("_pt") and x not in ("none", "logpolar")]),
                 ("Pretrained first convolution kept", [x for x in pre if x.endswith("_pt") or x == "logpolar"])],
                "none",
                "ImageNet-pretrained backbones: each arm minus \\texttt{none}, percentage points, paired by backbone "
                "and seed. \\texttt{\\_pt} arms keep the pretrained first convolution and start as \\texttt{none}. "
                "Bold: the largest gain in each group.",
                "tab:pt")

    # the star-graph networks, all in one table: they have no backbone, so they never share a table with
    # the per-backbone CNN arms; metrics on every task, kappa on the ordinal one, and the cost
    keys = {ds: ("auc", "bacc", "qwk") if ds.startswith("retina") else ("auc", "bacc") for ds in a.datasets}
    rows = []
    for g in a.graph:
        n, m = (None, None) if a.no_cost else graph_cost(g)
        rows.append([tt(f"star_{g}")] + [pct(*mean_sd(runs.gvalues(ds, g, key))) for ds in a.datasets for key in keys[ds]]
                    + ([DASH, DASH] if n is None else [f"{n / 1e6:.2f}", f"{m / 1e6:.0f}"]))
    nm = sum(len(k) for k in keys.values())
    bold_best(rows, range(1, 1 + nm))
    bold_best(rows, range(1 + nm, 3 + nm), lower=True)
    # printed transposed (one column per network): ten metric columns do not fit the page
    names = {"auc": "AUC", "bacc": "Balanced accuracy", "qwk": "Kappa (QWK)"}
    labels = [(ds, names[k]) for ds in a.datasets for k in keys[ds]] + [("cost", "Parameters (M)"), ("cost", "MACs (M)")]
    ncol = 1 + len(a.graph)
    out = []
    for j, (ds, name) in enumerate(labels):
        if j == 0 or labels[j - 1][0] != ds:
            out.append(rf"\multicolumn{{{ncol}}}{{l}}{{\emph{{{'Cost' if ds == 'cost' else DS_NAME.get(ds, ds)}}}}} \\")
        out.append([name] + [r[1 + j] for r in rows])
    hdr = ["Metric" + "".join(f" & {tt(g)}" for g in a.graph) + r" \\"]
    write_table(os.path.join(tdir, "graph.tex"),
                f"The star-graph networks (\\texttt{{star\\_}} prefix omitted), trained from scratch with no backbone: "
                f"test AUC, balanced accuracy and, on the ordinal RetinaMNIST, quadratic weighted kappa "
                f"($\\times100$), mean$\\pm$std over {nsd}; parameters and multiply-accumulates counted as in "
                f"Table~\\ref{{tab:cost}}. Best network per row in bold. The CNNs trained from scratch are in "
                f"Table~\\ref{{tab:scratch}}.",
                "tab:graph", "l" + "r" * len(a.graph), hdr, out, runs.note())

    # hybrids: pretrained CNN + star graph, against the pretrained and the scratch plain image
    if a.hybrid:
        refs = [(tt(x) + "$^\\ast$", lambda ds, key, x=x: runs.values(ds, x, key)) for x in ("none", "none_scratch")]
        refs += [(tt(h) + "$^\\ast$", lambda ds, key, h=h: runs.values(ds, h, key)) for h in a.hybrid]
        rows = [[label] + [pct(*mean_sd(get(ds, key))) for ds in a.datasets for key in ("auc", "bacc")]
                for label, get in refs]
        bold_best(rows, range(1, 1 + 2 * len(a.datasets)))
        rows.append(rf"\midrule \multicolumn{{{1 + 2 * len(a.datasets)}}}{{l}}{{\emph{{Minus \texttt{{none}}, "
                    rf"paired by backbone and seed: $\Delta$AUC (wins) and $\Delta$BAcc}}}} \\")
        deltas = []
        for h in a.hybrid:
            cells = [tt(h)]
            for ds in a.datasets:
                d = runs.delta(ds, h, "none")
                cells += [f"{pct(mean_sd(d)[0], signed=True)} ({wins(d)})",   # no std: the table must fit
                          pct(mean_sd(runs.delta(ds, h, "none", "bacc"))[0], signed=True)]
            deltas.append(cells)
        rows += bold_best(deltas, range(1, 1 + 2 * len(a.datasets)), positive=True)
        hdr = [" & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{DS_NAME.get(ds, ds)}}}" for ds in a.datasets) + r" \\",
               "Model" + " & AUC & BAcc" * len(a.datasets) + r" \\"]
        write_table(os.path.join(tdir, "hybrid.tex"),
                    f"Pretrained CNN + star graph: \\texttt{{hys}} = serial (ImageNet-pretrained stem to stride 8 "
                    f"gives the level-0 star features), \\texttt{{hyp}} = parallel (full pretrained CNN beside the "
                    f"graph net, logits summed, the graph head zero at initialisation); \\texttt{{\\_scratch}} = "
                    f"the serial network with a random stem. Test AUC and balanced accuracy (\\%), mean$\\pm$std "
                    f"over {nsd}, best per column in bold; the cellular network alone is in "
                    f"Table~\\ref{{tab:graph}}. $^\\ast$Mean over the backbones and seeds.",
                    "tab:hybrid", "l" + "rr" * len(a.datasets), hdr, rows, runs.note())

        # the same hybrids per backbone, on every task: the cells behind the backbone-averaged rows above
        pb = ["none"] + [h for h in ("hys_cellgnn", "hys_cellgnn_coarse", "hyp_cellgnn") if h in a.hybrid]
        if len(pb) > 1:
            per_backbone_table(os.path.join(tdir, "per_backbone.tex"), runs, a, pb, "none",
                               f"Per backbone, on all five tasks: test AUC and balanced accuracy (\\%), "
                               f"mean$\\pm$std over {nsd}. \\texttt{{none}} is the full ImageNet-pretrained "
                               f"backbone; each hybrid of the block is built on that same backbone "
                               f"(\\texttt{{hys}} = serial, \\texttt{{hyp}} = parallel, as in "
                               f"Table~\\ref{{tab:hybrid}}, which averages these rows over the backbones). "
                               f"Bold: a hybrid at least level with \\texttt{{none}} at the printed precision "
                               f"in that backbone and task; a superscript gives the number of seeds of a cell "
                               f"where runs are missing.",
                               "tab:perbackbone")

    # the ordinal task: quadratic weighted kappa of every CNN arm (the graph nets are in tables/graph.tex)
    for ds in [d for d in a.datasets if d.startswith("retina")]:
        rows = [rf"\multicolumn{{{1 + len(a.backbones)}}}{{l}}{{\emph{{ImageNet-pretrained}}}} \\"]
        rows += [[tt(arm)] + [pct(*mean_sd(runs.values(ds, arm, "qwk", bb=bb))) for bb in a.backbones] for arm in pre]
        rows.append(rf"\multicolumn{{{1 + len(a.backbones)}}}{{l}}{{\emph{{From scratch}}}} \\")
        rows += [[tt(arm)] + [pct(*mean_sd(runs.values(ds, arm, "qwk", bb=bb))) for bb in a.backbones] for arm in scr]
        if a.hybrid:
            rows.append(rf"\multicolumn{{{1 + len(a.backbones)}}}{{l}}{{\emph{{Pretrained CNN + star graph}}}} \\")
            rows += [[tt(h)] + [pct(*mean_sd(runs.values(ds, h, "qwk", bb=bb))) for bb in a.backbones]
                     for h in a.hybrid]
        bold_best(rows, range(1, 1 + len(a.backbones)))
        write_table(os.path.join(tdir, "qwk.tex"),
                    f"{DS_NAME.get(ds, ds)}: quadratic weighted kappa ($\\times100$) of the test predictions, the metric "
                    f"of the diabetic-retinopathy grading challenge, mean$\\pm$std over {nsd}; best per backbone and "
                    f"regime in bold. The star-graph networks are in Table~\\ref{{tab:graph}}.", "tab:qwk",
                    "l" + "r" * len(a.backbones), ["Arm" + "".join(rf" & \texttt{{{b}}}" for b in a.backbones) + r" \\"],
                    rows, runs.note())
        break

    if a.confirm_datasets:
        confirm_table(os.path.join(tdir, "confirm.tex"), runs, a, nsd)

    if not a.no_cost:
        cost_table(os.path.join(tdir, "cost.tex"), a)
    constellation_figure(os.path.join(adir, "constellation.pdf"), data, plt)
    ablation_figure(os.path.join(adir, "ablation.pdf"), runs, a, scr, ref_s, plt)
    size_figure(os.path.join(adir, "size.pdf"), runs, a, plt)
    print(f"tables -> {tdir}, figures -> {adir}")


if __name__ == "__main__":
    main()
