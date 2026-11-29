#!/usr/bin/env python3
"""Aggregate the constellation input experiment (constellation.sh) from whatever has finished.

    python tools/constellation_table.py --root output/train/constellation

Scans <root>/<dataset>/<dataset>_sr_<backbone>_<arm>_s<seed>_{test,val}/summary.csv (the
best-on-val checkpoint evaluated on each split). Writes <root>/summary.txt: per dataset, test
AUC and test BAcc as mean±std over the seeds found, arms x backbones, with the seed count, then
the same on val; then the star-graph networks (stargraph.sh, <dataset>_star_<model>_s<seed>)
beside the CNNs trained from scratch. The hybrids (hybrid.sh, <dataset>_<hys|hyp>_<backbone>_<kind>
[_scratch]_s<seed>) sit in the arms x backbones grid as arm <hys|hyp>_<kind>[_scratch].
<root>/summary.csv has one row per run and split.
"""

from __future__ import annotations

import argparse
import csv
import os
import re

from table_utils import fmt, read_run as _read_run


def read_run(d):
    """table_utils.read_run plus "qwk", the quadratic weighted kappa of the saved test
    predictions (confusion_matrix.csv) -- the metric of ordinal grading (the DR challenge)."""
    rec = _read_run(d)
    cm = os.path.join(d, "confusion_matrix.csv")
    if rec is not None and os.path.isfile(cm):
        import json
        from sklearn.metrics import cohen_kappa_score
        with open(cm) as f:
            r = list(csv.DictReader(f))[-1]
        rec["qwk"] = float(cohen_kappa_score(json.loads(r["eval_y_true"]), json.loads(r["eval_y_pred"]),
                                             weights="quadratic"))
    return rec

ARM_ORDER = ["none", "haar", "stars", "hstars", "const", "pconst", "hconst", "logpolar", "const_pt", "hconst_pt",
             "none_scratch", "haar_scratch", "logpolar_scratch", "stars_scratch", "hstars_scratch",
             "const_scratch", "pconst_scratch", "uconst_scratch", "hconst_scratch", "hconst2_scratch", "hconst4_scratch",
             "stars2", "const2", "hconst2", "stars4", "const4", "hconst4",
             "hys_cellgnn", "hys_cellgnn_scratch", "hyp_cellgnn"]
GRAPH_MODELS = ("gnn", "cellgnn", "hgnn", "gnn_noedge", "gnn_flat")
# derma_c: DermaMNIST on the lesion-grouped split (tools/prepare_dermamnist_c.py), the leakage
# check of the IJIST revision; it is a separate dataset, never a replacement for derma
DATASETS = ("breast", "retina", "retina_graham", "derma", "derma_c", "organs", "pneumonia")


def metrics(ds):
    m = [("auc", "AUC"), ("bacc", "BAcc")]
    return m + [("qwk", "QWK")] if ds.startswith("retina") else m
BACKBONES = ("shf05", "sqz11", "mnv3s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="output/train/constellation")
    a = ap.parse_args()

    pat = re.compile(r"^(\w+?)_sr_(shf05|sqz11|mnv3s)_(\w+)_s(\d+)_(test|val)$")
    gpat = re.compile(r"^(\w+?)_star_(gnn|cellgnn|hgnn|gnn_noedge|gnn_flat)_s(\d+)_(test|val)$")
    # hybrid.sh: <ds>_<hys|hyp>_<bb>_<kind>[_scratch]_s<seed>, listed as arm <hys|hyp>_<kind>[_scratch]
    hpat = re.compile(r"^(\w+?)_(hys|hyp)_(shf05|sqz11|mnv3s)_(\w+)_s(\d+)_(test|val)$")
    runs, rows, graph = {}, [], {}
    for ds in DATASETS:
        d = os.path.join(a.root, ds)
        if not os.path.isdir(d):
            continue
        for name in sorted(os.listdir(d)):
            g = gpat.match(name)
            if g and g.group(1) == ds:
                _, model, seed, split = g.groups()
                rec = read_run(os.path.join(d, name))
                if rec is not None:
                    graph.setdefault((ds, split, model), []).append(rec)
                    rows.append({"dataset": ds, "split": split, "backbone": f"star_{model}", "arm": "graph",
                                 "seed": seed, **{k: v for k, v in rec.items() if k not in ("recall_per_class", "qwk")},
                         "qwk": rec.get("qwk")})
                continue
            m, h = pat.match(name), hpat.match(name)
            if h and h.group(1) == ds:
                _, p, bb, kind, seed, split = h.groups()
                arm = f"{p}_{kind}"
            elif m and m.group(1) == ds:
                _, bb, arm, seed, split = m.groups()
            else:
                continue
            rec = read_run(os.path.join(d, name))
            if rec is None:
                continue
            runs.setdefault((ds, split, bb, arm), []).append(rec)
            rows.append({"dataset": ds, "split": split, "backbone": bb, "arm": arm, "seed": seed,
                         **{k: v for k, v in rec.items() if k not in ("recall_per_class", "qwk")},
                         "qwk": rec.get("qwk")})

    L = ["Constellation input experiment: best-on-val checkpoint, mean±std over seeds (n = seeds found)",
         "none = image; haar = 1 Haar level; const = stars + h/v/d links at scales 1,2,4; "
         "stars = the star bands alone (control);",
         "hconst = hyperbolic constellation (Poisson extension into H^3, h/v/up links); "
         "logpolar = (log r, angle) resampling, plain model;",
         "_pt = pretrained first conv kept (image bands -> pretrained filters, other bands -> zero-init);",
         "_scratch = no pretraining anywhere (whole network random init);",
         "star graph nets (from scratch, image in): gnn = gated GNN on stars + links; cellgnn = + square "
         "faces; hgnn = hyperbolic (Poincare ball)",
         "hybrids (hybrid.sh): hys = pretrained stem to stride 8 -> star graph; hyp = full pretrained CNN + "
         "star graph, logits summed"]
    for ds in DATASETS:
        for split in ("test", "val"):
            bbs = [bb for bb in BACKBONES if any(k[:3] == (ds, split, bb) for k in runs)]
            if not bbs:
                continue
            arms = sorted({k[3] for k in runs if k[:2] == (ds, split)},
                          key=lambda x: (ARM_ORDER.index(x) if x in ARM_ORDER else 99, x))
            for key, name in metrics(ds):
                L += ["", f"== {ds}: {split} {name}",
                      f"{'arm':<15}" + "".join(f"| {bb:^14} " for bb in bbs)]
                for arm in arms:
                    cells = []
                    for bb in bbs:
                        v = [r[key] for r in runs.get((ds, split, bb, arm), []) if key in r]
                        cells.append(f"| {fmt(v)[:10]} n={len(v)} " if v else f"| {'--':^14} ")
                    L.append(f"{arm:<15}" + "".join(cells))

    # star-graph networks vs the CNNs trained from scratch (the fair comparison: nothing pretrained)
    NAME = {"auc": "AUC", "bacc": "BAcc", "qwk": "QWK"}
    for ds in DATASETS:
        if not any(k[0] == ds for k in graph):
            continue
        cols = [(sp, key) for sp in ("test", "val") for key in ("auc", "bacc")]
        if ds.startswith("retina"):
            cols.append(("test", "qwk"))
        L += ["", f"== {ds}: star graph nets vs CNNs from scratch",
              f"{'model':<26}" + "".join(f"| {sp + ' ' + NAME[k]:^14} " for sp, k in cols)]
        refs = [(f"{bb} {arm}", lambda sp, bb=bb, arm=arm: runs.get((ds, sp, bb, arm), []))
                for arm in ("none_scratch", "hconst_scratch") for bb in BACKBONES]
        mods = [(f"star_{g}", lambda sp, g=g: graph.get((ds, sp, g), [])) for g in GRAPH_MODELS]
        for label, get in refs + mods:
            if not any(get(sp) for sp in ("test", "val")):
                continue
            cells = []
            for sp, key in cols:
                v = [r[key] for r in get(sp) if key in r]
                cells.append(f"| {fmt(v)[:10]} n={len(v)} " if v else f"| {'--':^14} ")
            L.append(f"{label:<26}" + "".join(cells))

    text = "\n".join(L) + "\n"
    os.makedirs(a.root, exist_ok=True)
    with open(os.path.join(a.root, "summary.txt"), "w") as f:
        f.write(text)
    if rows:
        with open(os.path.join(a.root, "summary.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
    print(text)


if __name__ == "__main__":
    main()
