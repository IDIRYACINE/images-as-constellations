#!/usr/bin/env python3
"""Paired significance tests and test-set confidence intervals for the constellation paper.

Written for the IJIST revision (reviewer comment 6): "The paired win counts reflect only training
randomness on a fixed test set, so a corrected paired test and test-set confidence intervals are
needed." The paper reports, for every comparison, a mean difference over 15 (backbone, seed)
pairs and the number of pairs in which the arm is ahead. Neither says whether a difference
survives multiple comparisons, and neither says anything about the finite test set: BreastMNIST
has 156 test images, so its AUC is uncertain by about 3 points whatever the training noise.

Two sources of uncertainty, answered separately.

TRAINING NOISE, over the 15 (backbone, seed) pairs of one comparison:
    exact two-sided sign test on the pairs (the test the win counts actually imply) and the
    Wilcoxon signed-rank test, both Holm-corrected WITHIN A FAMILY of comparisons that the paper
    reads together -- the 30 cells of the ablation table are one family, the hybrid contrasts
    another. Holm is used rather than Bonferroni because it is uniformly more powerful and makes
    no independence assumption.

TEST-SET SIZE, for one arm on one dataset:
    the analytic Hanley-McNeil standard error of the AUC, which needs only the AUC itself and the
    class counts, and a stratified bootstrap over the test images (class counts held fixed) for
    balanced accuracy. One resample of the image indices is applied to all five seeds at once and
    the statistic recomputed is the quantity the paper reports, the mean over seeds; a contrast
    resamples the same images for both arms, so its interval is paired the way the paper's own
    comparisons are.

    The AUC is deliberately NOT bootstrapped. The runs of the submitted paper stored their
    probabilities rounded to six decimals, which saturates confident predictions at exactly 0 and
    1 -- a median of 18% and up to 89% of the predictions on the binary tasks. Those ties change
    the AUC recomputed from the file by a median of 4e-5 but by more than one point on 47 of the
    1545 runs, so a bootstrap of the AUC from these files would measure the rounding as much as
    the test set. The saved class predictions have no such problem, so balanced accuracy is
    bootstrapped exactly, and the AUC's uncertainty is given by the closed form instead, computed
    from the full-precision AUC the trainer logged. This is a representative test-set interval,
    not a confidence interval for the mean over seeds. The closed form is also what the reviewer's
    "roughly 3 points" on BreastMNIST refers to. (The trainer now stores full precision, so newer
    runs can be bootstrapped on either metric; drivers/vision/main.py.)
    DeLong is not used: it would cover only the binary tasks and would need the same
    probabilities.

    The paired tests above are unaffected by any of this: they read the AUC the trainer logged in
    summary.csv, not a recomputed one.

The predictions this needs were already saved by every run: <run>_test/confusion_matrix.csv holds
eval_y_true, eval_y_pred and eval_y_prob (the positive-class probability for a binary task, the
full N x K matrix otherwise). Nothing is retrained and no checkpoint is needed. Before anything is
computed, every run's balanced accuracy is recomputed from the saved class predictions and must
match summary.csv exactly, which is what proves the parser reads the right file in the right
order; the AUC is recomputed too and its disagreement is reported as the rounding diagnostic
above, failing only on a gap too large to be rounding.

    python tools/constellation_stats.py                     # all families, writes the tables
    python tools/constellation_stats.py --no-bootstrap      # paired tests only (fast)
    python tools/constellation_stats.py --resamples 10000   # tighter intervals

Writes paper/tables/{stats_ablation,stats_hybrid,ci}.tex and, beside the runs,
stats.csv with every number for the response letter.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys

import numpy as np
from scipy import stats
from sklearn.metrics import recall_score, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
PAPER = os.path.join(ROOT, "paper")
TABLES = os.path.join(PAPER, "tables")

DATASETS = ("breast", "retina_graham", "derma", "organs", "pneumonia")
NICE_DS = {"breast": "BreastMNIST", "retina_graham": "RetinaMNIST", "derma": "DermaMNIST",
           "organs": "OrganSMNIST", "pneumonia": "PneumoniaMNIST"}
BACKBONES = ("shf05", "sqz11", "mnv3s")
BINARY = ("breast", "pneumonia")

# one cell holds a whole split's probabilities as JSON (OrganSMNIST: 8827 images x 11 classes)
csv.field_size_limit(1 << 30)

PAT = re.compile(r"^(\w+?)_sr_(shf05|sqz11|mnv3s)_(\w+)_s(\d+)_test$")
HPAT = re.compile(r"^(\w+?)_(hys|hyp)_(shf05|sqz11|mnv3s)_(\w+)_s(\d+)_test$")

# Families of comparisons read together, so corrected together. Each entry is
# (family name, reference arm, [arms], [datasets]).
ABLATION_ARMS = ["stars_scratch", "const_scratch", "uconst_scratch", "hstars_scratch",
                 "pconst_scratch", "hconst_scratch", "hconst2_scratch", "hconst4_scratch",
                 "haar_scratch", "logpolar_scratch"]
FAMILIES = [
    ("ablation", "none_scratch", ABLATION_ARMS, ["breast", "retina_graham", "derma"]),
    ("hybrid", "none", ["hys_cellgnn", "hys_cellgnn_coarse", "hys_cellgnn48", "hyp_cellgnn",
                        "hys_mlp"], list(DATASETS)),
    ("pretrained", "none", ["stars", "const", "hconst", "haar", "logpolar", "const_pt",
                            "hconst_pt"], ["breast", "retina_graham", "derma"]),
]
# Contrasts that are not "arm vs the plain image": the graph network against the control that
# keeps its stem but not its message passing is the one reviewer comment 2 turns on.
EXTRA_CONTRASTS = [("mlp_control", "hys_mlp", ["hys_cellgnn", "hys_cellgnn_coarse"], list(DATASETS))]


def parse(name: str, ds: str):
    h = HPAT.match(name)
    if h and h.group(1) == ds:
        _, p, bb, kind, seed = h.groups()
        return bb, f"{p}_{kind}", int(seed)
    m = PAT.match(name)
    if m and m.group(1) == ds:
        _, bb, arm, seed = m.groups()
        return bb, arm, int(seed)
    return None


def load(root: str, check: bool = True) -> dict:
    """{(dataset, arm, backbone, seed): {y, p, auc, bacc}} from the saved test predictions."""
    runs, bad = {}, []
    for ds in DATASETS:
        d = os.path.join(root, ds)
        if not os.path.isdir(d):
            continue
        for name in sorted(os.listdir(d)):
            key = parse(name, ds)
            if key is None:
                continue
            bb, arm, seed = key
            cm = os.path.join(d, name, "confusion_matrix.csv")
            sm = os.path.join(d, name, "summary.csv")
            if not (os.path.isfile(cm) and os.path.isfile(sm)):
                continue
            with open(cm) as f:
                row = list(csv.DictReader(f))[-1]
            y = np.asarray(json.loads(row["eval_y_true"]))
            pred = np.asarray(json.loads(row["eval_y_pred"]))
            prob = np.asarray(json.loads(row["eval_y_prob"]), dtype=np.float64)
            with open(sm) as f:
                s = list(csv.DictReader(f))[-1]
            auc, bacc = float(s["eval_auc_roc"]), float(s["eval_recall"])
            gaps = []
            if check:
                got_auc = auc_of(y, prob)
                got_bacc = recall_score(y, pred, average="macro", zero_division=0)
                # balanced accuracy comes from the saved class predictions: it must be exact, and
                # that is the check that the parser reads the right rows in the right order
                if abs(got_bacc - bacc) > 1e-9 or abs(got_auc - auc) > 0.05:
                    bad.append((ds, arm, bb, seed, auc, got_auc, bacc, got_bacc))
                gaps.append(abs(got_auc - auc))
            runs[(ds, arm, bb, seed)] = {"y": y, "p": prob, "auc": auc, "bacc": bacc,
                                         "pred": pred, "gap": gaps[0] if gaps else 0.0}
    if bad:
        for b in bad[:10]:
            print(f"MISMATCH {b[0]} {b[1]} {b[2]} s{b[3]}: auc {b[4]:.6f} vs {b[5]:.6f}, "
                  f"bacc {b[6]:.6f} vs {b[7]:.6f}", file=sys.stderr)
        raise SystemExit(f"{len(bad)} run(s) do not reproduce from their saved predictions; "
                         "the parser or the files are wrong -- fix before using any number here")
    if check and runs:
        g = np.array([r["gap"] for r in runs.values()])
        print(f"check: balanced accuracy reproduces exactly on all {len(runs)} runs; "
              f"AUC recomputed from the stored probabilities differs by a median of {np.median(g):.1e} "
              f"and by >1 point on {(g > 0.01).sum()} of them (six-decimal rounding), which is why "
              f"the AUC interval is analytic")
    return runs


def auc_of(y: np.ndarray, p: np.ndarray) -> float:
    """The trainer's AUC: positive-class AUC when binary, macro one-vs-rest otherwise."""
    if p.ndim == 1:
        return float(roc_auc_score(y, p))
    return float(roc_auc_score(y, p, multi_class="ovr"))


def seeds_of(runs, ds, arm):
    return sorted({k[3] for k in runs if k[0] == ds and k[1] == arm})


def pairs(runs, ds, arm, ref, key="auc"):
    """Per (backbone, seed): the arm's metric minus the reference's, in percentage points."""
    out = []
    for bb in BACKBONES:
        for seed in seeds_of(runs, ds, arm):
            a, b = runs.get((ds, arm, bb, seed)), runs.get((ds, ref, bb, seed))
            if a is not None and b is not None:
                out.append(100.0 * (a[key] - b[key]))
    return np.asarray(out)


def sign_test(d: np.ndarray) -> float:
    nz = d[d != 0]
    if nz.size == 0:
        return 1.0
    return float(stats.binomtest(int((nz > 0).sum()), nz.size, 0.5).pvalue)


def wilcoxon(d: np.ndarray) -> float:
    nz = d[d != 0]
    if nz.size < 1:
        return 1.0
    try:
        return float(stats.wilcoxon(nz).pvalue)
    except ValueError:
        return 1.0


def holm(p: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, order preserved."""
    n = len(p)
    order = sorted(range(n), key=lambda i: p[i])
    adj, run = [0.0] * n, 0.0
    for rank, i in enumerate(order):
        run = max(run, (n - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


# ---------------------------------------------------------------- test-set bootstrap

def class_spans(y: np.ndarray) -> list[tuple[int, int]]:
    """The column range each class occupies in a stratified resample built by strat_indices."""
    spans, at = [], 0
    for c in np.unique(y):
        k = int((y == c).sum())
        spans.append((at, at + k))
        at += k
    return spans


def strat_indices(y: np.ndarray, rng: np.random.Generator, n: int) -> np.ndarray:
    """n stratified resamples of the test set, (n, N): classes keep their exact counts."""
    out = np.empty((n, y.size), dtype=np.int64)
    at = 0
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        out[:, at:at + idx.size] = rng.choice(idx, size=(n, idx.size), replace=True)
        at += idx.size
    return out


def boot_bacc(runs, ds, arm, idx: np.ndarray) -> np.ndarray:
    """Mean balanced accuracy over backbones and seeds, on each resample of the test images.

    Computed from the saved class predictions, which are exact, so this interval measures the
    test set and nothing else. Vectorised: per run, a hit/miss indicator per class is averaged
    over each resample's indices, which is what macro recall is.
    """
    members = [runs[k] for k in runs if k[0] == ds and k[1] == arm]
    if not members:
        return np.empty(0)
    y = members[0]["y"]
    spans = class_spans(y)
    tot = np.zeros(idx.shape[0])
    for r in members:
        # within a class's columns of a stratified resample, "correct" is exactly "predicted
        # this class", so a class's recall is the mean of the global correctness indicator there
        correct = (r["pred"] == r["y"]).astype(np.float64)
        drawn = correct[idx]
        tot += np.mean([drawn[:, a:b].mean(1) for a, b in spans], axis=0)
    return 100.0 * tot / len(members)


def hanley_mcneil(auc: float, n_pos: int, n_neg: int) -> float:
    """Standard error of a binary AUC from its value and the class counts (Hanley & McNeil 1982)."""
    q1 = auc / (2 - auc)
    q2 = 2 * auc ** 2 / (1 + auc)
    var = (auc * (1 - auc) + (n_pos - 1) * (q1 - auc ** 2) + (n_neg - 1) * (q2 - auc ** 2)) / (n_pos * n_neg)
    return float(np.sqrt(max(var, 0.0)))


def auc_se(r: dict) -> float:
    """Hanley-McNeil standard error of a run's AUC.

    Binary: the closed form on the logged AUC and the class counts, exact. Multiclass: the mean
    of the per-class one-vs-rest standard errors, which treats the K one-vs-rest problems as if
    they were independent -- an approximation, and the only quantity here that uses the stored
    probabilities at all (through the per-class AUCs, which enter a variance formula that is
    insensitive to their last digits).
    """
    y, p = r["y"], r["p"]
    if p.ndim == 1:
        return hanley_mcneil(r["auc"], int((y == 1).sum()), int((y == 0).sum()))
    ses = []
    for c in range(p.shape[1]):
        pos = int((y == c).sum())
        neg = int(y.size - pos)
        if 0 < pos < y.size:
            ses.append(hanley_mcneil(float(roc_auc_score(y == c, p[:, c])), pos, neg))
    return float(np.mean(ses)) if ses else float("nan")


# ---------------------------------------------------------------- LaTeX

GEN = "% GENERATED by tools/constellation_stats.py -- do not edit; rerun it\n"


def p_str(p: float) -> str:
    if p < 0.001:
        return "$<$0.001"
    return f"{p:.3f}"


def mark(p: float) -> str:
    return "\\textbf{" + p_str(p) + "}" if p < 0.05 else p_str(p)


def write_ablation(rows, path):
    ds_list = ["breast", "retina_graham", "derma"]
    L = [GEN, "\\begin{table}[htbp]\n\\centering\n",
         "\\caption{From scratch, the comparisons of Table~\\ref{tab:ablation} tested. "
         "$\\Delta$AUC and wins are over the 15 (backbone, seed) pairs; $p$ is the exact two-sided "
         "sign test on those pairs and $p_{\\mathrm{H}}$ the same after Holm correction over all "
         "30 comparisons of this table, which are read together. Bold: $p<0.05$. Every arm is "
         "trained from scratch (suffix \\texttt{\\_scratch} omitted).}\n",
         "\\label{tab:stats-ablation}\n\\scriptsize\n\\setlength{\\tabcolsep}{2pt}\n",
         "\\begin{tabular}{l" + "rrrr" * len(ds_list) + "}\n\\toprule\n",
         " & " + " & ".join("\\multicolumn{4}{c}{" + NICE_DS[d] + "}" for d in ds_list) + " \\\\\n",
         "Arm & " + " & ".join(["$\\Delta$AUC & wins & $p$ & $p_{\\mathrm{H}}$"] * len(ds_list)) + " \\\\\n",
         "\\midrule\n"]
    for arm in ABLATION_ARMS:
        cells = []
        for d in ds_list:
            r = rows.get((d, arm))
            cells.append(f"{r['delta']:+.1f} & {r['wins']}/{r['n']} & {p_str(r['p'])} & {mark(r['holm'])}"
                         if r else "-- & -- & -- & --")
        L.append(f"\\texttt{{{arm.replace('_scratch', '').replace('_', chr(92) + '_')}}} & "
                 + " & ".join(cells) + " \\\\\n")
    L += ["\\bottomrule\n\\end{tabular}\n\\end{table}\n"]
    open(path, "w").write("".join(L))


def write_hybrid(rows, path):
    L = [GEN, "\\begin{table}[htbp]\n\\centering\n",
         "\\caption{The contrasts of Section~\\ref{sec:res-hybrid} tested. $\\Delta$AUC and "
         "$\\Delta$BAcc are means over the 15 (backbone, seed) pairs in percentage points; wins "
         "are the pairs in which the first arm is ahead; $p$ is the exact two-sided sign test on "
         "those pairs and $p_{\\mathrm{H}}$ the same after Holm correction within its family: the "
         "25 contrasts against \\texttt{none} form one family, the 10 contrasts against "
         "\\texttt{hys\\_mlp} another. The interval is the 95\\% paired bootstrap of $\\Delta$BAcc over the "
         "test images, the same images drawn for both arms. Bold: $p<0.05$.}\n",
         "\\label{tab:stats-hybrid}\n\\footnotesize\n",
         "\\begin{tabular}{llrrlrrr}\n\\toprule\n",
         "Contrast & Dataset & $\\Delta$AUC & $\\Delta$BAcc & 95\\% CI & wins & $p$ & "
         "$p_{\\mathrm{H}}$ \\\\\n\\midrule\n"]
    last = None
    for (label, ds), r in rows.items():
        name = label if label != last else ""
        last = label
        ci = f"[{r['lo']:+.1f}, {r['hi']:+.1f}]" if r.get("lo") is not None else "--"
        db = f"{r['delta_bacc']:+.1f}" if r.get("delta_bacc") is not None else "--"
        L.append(f"{name} & {NICE_DS[ds]} & {r['delta']:+.1f} & {db} & {ci} & {r['wins']}/{r['n']} & "
                 f"{p_str(r['p'])} & {mark(r['holm'])} \\\\\n")
    L += ["\\bottomrule\n\\end{tabular}\n\\end{table}\n"]
    open(path, "w").write("".join(L))


def write_ci(rows, path, se, resamples):
    L = [GEN, "\\begin{table}[htbp]\n\\centering\n",
         "\\caption{How much the finite test set alone allows to be resolved, for the plain "
         "pretrained backbone and the proposed models. Both metrics are means over three "
         "backbones and five seeds. The AUC interval is $\\pm1.96$ Hanley--McNeil standard "
         "errors evaluated at the reported mean AUC; it describes sampling uncertainty for a "
         "representative run, not uncertainty of the mean over seeds. The "
         "balanced-accuracy interval is a 95\\% stratified bootstrap over the test images ("
         + f"{resamples}" + " resamples, class counts held fixed). These intervals measure the "
         "finite test set, not training randomness, and they are wide: on the smallest test sets ("
         + ", ".join(f"{NICE_DS[d]}, $\\pm${100 * 1.96 * s:.1f} points" for d, s in se.items())
         + ") no difference of the size reported in this paper can be resolved from the test set "
         "alone. Paired comparisons are therefore reported as exploratory comparisons on the "
         "same images, not as evidence of population-level equivalence or superiority.}\n",
         "\\label{tab:ci}\n\\footnotesize\n",
         "\\begin{tabular}{llrlrl}\n\\toprule\n",
         " & & \\multicolumn{2}{c}{AUC} & \\multicolumn{2}{c}{Balanced accuracy} \\\\\n",
         "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\n",
         "Dataset & Arm & mean & 95\\% interval & mean & 95\\% interval \\\\\n\\midrule\n"]
    last = None
    for (ds, arm), r in rows.items():
        name = NICE_DS[ds] if ds != last else ""
        last = ds
        b = f"[{r['lo']:.1f}, {r['hi']:.1f}]" if r.get("lo") is not None else "--"
        L.append(f"{name} & \\texttt{{{arm.replace('_', chr(92) + '_')}}} & {r['auc']:.1f} & "
                 f"[{r['auc_lo']:.1f}, {r['auc_hi']:.1f}] & {r['bacc']:.1f} & {b} \\\\\n")
    L += ["\\bottomrule\n\\end{tabular}\n\\end{table}\n"]
    open(path, "w").write("".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(ROOT, "output", "train", "constellation"))
    ap.add_argument("--resamples", type=int, default=2000)
    ap.add_argument("--no-bootstrap", action="store_true")
    ap.add_argument("--seed", type=int, default=20261115)
    a = ap.parse_args()

    runs = load(a.root)
    print(f"loaded {len(runs)} test runs")

    out_rows = []
    rng = np.random.default_rng(a.seed)
    idx_cache = {}

    def indices(ds, arm):
        if ds not in idx_cache:
            y = next(r["y"] for k, r in runs.items() if k[0] == ds and k[1] == arm)
            idx_cache[ds] = strat_indices(y, rng, a.resamples)
        return idx_cache[ds]

    # ---- paired tests, family by family
    ablation_rows, hybrid_rows = {}, {}
    for fam, ref, arms, ds_list in FAMILIES + EXTRA_CONTRASTS:
        cells, ps = [], []
        for arm in arms:
            for ds in ds_list:
                d = pairs(runs, ds, arm, ref)
                if d.size == 0:
                    continue
                cells.append((ds, arm, d))
                ps.append(sign_test(d))
        if not cells:
            continue
        adj = holm(ps)
        for (ds, arm, d), p, h in zip(cells, ps, adj):
            rec = {"family": fam, "arm": arm, "ref": ref, "dataset": ds, "n": d.size,
                   "delta": float(d.mean()), "std": float(d.std(ddof=1)) if d.size > 1 else 0.0,
                   "wins": int((d > 0).sum()), "p": p, "holm": h, "wilcoxon": wilcoxon(d)}
            if not a.no_bootstrap:
                i = indices(ds, arm)
                b = boot_bacc(runs, ds, arm, i) - boot_bacc(runs, ds, ref, i)
                if b.size:
                    rec["lo"], rec["hi"] = (float(x) for x in np.percentile(b, [2.5, 97.5]))
                    rec["delta_bacc"] = float(pairs(runs, ds, arm, ref, key="bacc").mean())
            out_rows.append(rec)
            if fam == "ablation":
                ablation_rows[(ds, arm)] = rec
            if fam in ("hybrid", "mlp_control"):
                label = (f"\\texttt{{{arm.replace('_', chr(92) + '_')}}} $-$ "
                         f"\\texttt{{{ref.replace('_', chr(92) + '_')}}}")
                hybrid_rows[(label, ds)] = rec
        sig = sum(1 for x in adj if x < 0.05)
        print(f"family {fam:12s}: {len(ps):2d} comparisons, {sig} survive Holm at 0.05")
        for (ds, arm, d), h in zip(cells, adj):
            if h < 0.05:
                print(f"    {arm} on {ds}: {d.mean():+.2f} AUC, {int((d > 0).sum())}/{d.size} wins, p_Holm={h:.4f}")

    # ---- per-arm test-set intervals for the headline models
    ci_rows = {}
    for ds in DATASETS:
        for arm in ("none", "hys_cellgnn", "hys_cellgnn_coarse", "hys_mlp"):
            members = [r for k, r in runs.items() if k[0] == ds and k[1] == arm]
            if not members:
                continue
            auc = 100.0 * float(np.mean([r["auc"] for r in members]))
            bacc = 100.0 * float(np.mean([r["bacc"] for r in members]))
            # the analytic standard error of one run's AUC, averaged over the runs: the test set's
            # contribution, which does not shrink with more seeds
            s = 100.0 * float(np.mean([auc_se(r) for r in members]))
            rec = {"auc": auc, "auc_lo": auc - 1.96 * s, "auc_hi": auc + 1.96 * s, "se": s,
                   "bacc": bacc, "lo": None, "hi": None}
            if not a.no_bootstrap:
                v = boot_bacc(runs, ds, arm, indices(ds, arm))
                rec["lo"], rec["hi"] = (float(x) for x in np.percentile(v, [2.5, 97.5]))
            ci_rows[(ds, arm)] = rec
            out_rows.append({"family": "ci", "arm": arm, "ref": "", "dataset": ds, "n": len(members),
                             "delta": auc, "std": s, "wins": 0, "p": 1.0, "holm": 1.0,
                             "wilcoxon": 1.0, "lo": rec["lo"], "hi": rec["hi"]})

    # the standard error the reviewer quotes, on the binary datasets where it is exact
    se = {}
    for ds in BINARY:
        k = next((k for k in runs if k[0] == ds and k[1] == "hys_cellgnn"), None)
        if k is None:
            continue
        r = runs[k]
        y = r["y"]
        se[ds] = hanley_mcneil(r["auc"], int((y == 1).sum()), int((y == 0).sum()))
        print(f"Hanley-McNeil SE of one AUC on {NICE_DS[ds]} "
              f"({int((y == 1).sum())}+/{int((y == 0).sum())}-, n={y.size}): {100 * se[ds]:.2f} points")

    os.makedirs(TABLES, exist_ok=True)
    if ablation_rows:
        write_ablation(ablation_rows, os.path.join(TABLES, "stats_ablation.tex"))
    if hybrid_rows:
        write_hybrid(hybrid_rows, os.path.join(TABLES, "stats_hybrid.tex"))
    if ci_rows and se:
        write_ci(ci_rows, os.path.join(TABLES, "ci.tex"), se, a.resamples)

    csv_path = os.path.join(a.root, "stats.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["family", "dataset", "arm", "ref", "n", "delta", "std",
                                          "wins", "p", "holm", "wilcoxon", "lo", "hi"])
        w.writeheader()
        for r in out_rows:
            w.writerow({k: r.get(k, "") for k in w.fieldnames})
    print(f"wrote {csv_path} and the tables in {TABLES}")


if __name__ == "__main__":
    main()
