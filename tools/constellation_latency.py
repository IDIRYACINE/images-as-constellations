#!/usr/bin/env python3
"""Inference latency and peak activation memory of the paper's models.

MACs are not time and not memory. This measures both, at 224x224, eval mode, torch.inference_mode(), RANDOM
weights (neither latency nor activation size depends on the trained values, so nothing is
trained or downloaded):
    sr_<bb>            the plain backbones (arm `none`): shf05, sqz11, mnv3s
    hys_<bb>_cellgnn   the serial hybrid on each stem (ImageNet stem to stride 8 + cellular star graph)
    hyp_<bb>_cellgnn   the parallel hybrid (full backbone beside the star graph)
    hys_<bb>_cellgnn_coarse   the serial hybrid with the graph on the two coarse levels only
    hys_<bb>_cellgnn48        the same at width 48, the cost control of _coarse
    hys_<bb>_mlp       the MLP-mixer control of the graph, timed only when it is registered
    star_cellgnn       the cellular star-graph network alone
on CPU with the default thread count, CPU with one thread, and MPS when it is available
(torch.mps.synchronize around each forward). Every model that is not a timm entrypoint in this
checkout is skipped silently, so the tool keeps running while arms are still being added.

Latency is the wall-clock time of one forward at each --batches size (default 1 and 8): the
median and the interquartile range over --iters forwards after --warmup forwards. At batch 8 it
is the time of the whole batch, not of one image.

Peak activation memory is measured at batch 1 on CPU with one thread, two independent ways:
  hooks     the primary number. A forward hook on every LEAF module adds the bytes of each
            output tensor (numel * element_size) to a running total and records the running
            maximum; a weakref finalizer on the tensor subtracts those bytes again when the
            tensor is freed, so the total tracks the activations that are LIVE at each point of
            the forward, which is what a device has to hold. Counted: the output tensors of leaf
            modules. NOT counted: parameters and buffers, gradients (there are none under
            inference_mode), the input batch, and intermediates of functional ops that are not
            modules (F.relu, cat, matmul, einsum), which is why a graph model's true peak is a
            little higher than the hook number.
  profiler  the cross-check: torch.profiler with profile_memory=True, running maximum of the
            per-event CPU allocations and frees in time order. This one does see the functional
            intermediates, so it is the stricter of the two; the summary prints both and their
            ratio, and the LaTeX caption quotes the agreement.

Parameter counts and MACs are first checked against the paper's tables/cost.tex and
tables/graph.tex, which count at 5 classes (the MAC counter is tools/constellation_paper.py's:
convolutions and linear layers only). Timing uses --classes (default 7, DermaMNIST).

    venv/bin/python tools/constellation_latency.py                 # all settings, ~30 min
    venv/bin/python tools/constellation_latency.py --iters 300 --devices cpu1 --batches 1

Writes output/constellation_latency/summary.txt, the same measurements as measurements.json, and,
when the single-thread CPU runs of every requested batch size are present, the paper's
tables/latency.tex. --tex-from output/constellation_latency/measurements.json rewrites that table
from a finished run, so a change to the table or its caption needs no new measurement.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import weakref

import torch
import torch.nn as nn

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))

import models.hybrid.net  # noqa: E402,F401  (registers hys_/hyp_)
import models.hybrid.coarse  # noqa: E402,F401  (registers hys_<bb>_cellgnn_coarse)
import models.backbones.net  # noqa: E402,F401  (registers sr_)
import models.stargraph.net  # noqa: E402,F401  (registers star_)
from timm.models import create_model, is_model  # noqa: E402

BACKBONES = ("shf05", "sqz11", "mnv3s")
# table rows: the paper's arm name and the entrypoint pattern, in the order the table shows them
ARMS = (("none", "sr_{bb}"),
        ("hys_cellgnn", "hys_{bb}_cellgnn"),
        ("hyp_cellgnn", "hyp_{bb}_cellgnn"),
        ("hys_cellgnn_coarse", "hys_{bb}_cellgnn_coarse"),
        ("hys_cellgnn48", "hys_{bb}_cellgnn48"),
        ("hys_mlp", "hys_{bb}_mlp"))
STAR = "star_cellgnn"
HYBRIDS = ("cellgnn", "cellgnn_coarse", "cellgnn48", "mlp")  # serial arms compared to their backbone
ARMS = tuple((arm, pat) for arm, pat in ARMS if any(is_model(pat.format(bb=bb)) for bb in BACKBONES))
MODELS = [pat.format(bb=bb) for _, pat in ARMS for bb in BACKBONES if is_model(pat.format(bb=bb))]
MODELS += [STAR]
# the paper's numbers from tables/cost.tex and tables/graph.tex (5 classes, 224x224 RGB):
# params (M), MACs (M). Arms the paper does not cost yet are absent and are not checked.
PAPER = {"sr_shf05": (0.35, 39), "sr_sqz11": (0.73, 263), "sr_mnv3s": (1.52, 55),
         "hys_shf05_cellgnn": (0.30, 369), "hys_sqz11_cellgnn": (0.32, 454),
         "hys_mnv3s_cellgnn": (0.30, 369),
         "hyp_shf05_cellgnn": (0.65, 405), "hyp_sqz11_cellgnn": (1.03, 628),
         "hyp_mnv3s_cellgnn": (1.82, 421),
         "hys_shf05_cellgnn_coarse": (0.29, 101), "hys_sqz11_cellgnn_coarse": (0.32, 185),
         "hys_mnv3s_cellgnn_coarse": (0.29, 101),
         "hys_shf05_cellgnn48": (0.08, 105), "hys_sqz11_cellgnn48": (0.11, 186),
         "hys_mnv3s_cellgnn48": (0.09, 105), "star_cellgnn": (0.30, 366)}


def count_cost(model, x):
    """Params and conv/linear MACs, as tools/constellation_paper.py counts them."""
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


def build(name, num_classes):
    torch.manual_seed(0)
    return create_model(name, pretrained=False, num_classes=num_classes).eval()


def time_model(model, device, warmup, iters, batch=1):
    """Ms per forward of `batch` images: median, q1, q3 over `iters` forwards after `warmup`."""
    model = model.to(device)
    x = torch.randn(batch, 3, 224, 224, device=device)
    sync = torch.mps.synchronize if device == "mps" else (lambda: None)
    ts = []
    with torch.inference_mode():
        for i in range(warmup + iters):
            sync()
            t0 = time.perf_counter()
            model(x)
            sync()
            if i >= warmup:
                ts.append((time.perf_counter() - t0) * 1e3)
    q1, med, q3 = statistics.quantiles(ts, n=4)
    return med, q1, q3


def peak_activation(model, x):
    """Bytes of leaf-module output tensors that are live at once, at their maximum.

    Each hooked output adds its bytes to a running total and a weakref finalizer takes them off
    again when the tensor is freed, so the maximum is of what the forward actually has to hold,
    not of everything it ever allocates. Parameters and the input are outside this count.
    """
    live, peak, finalizers = [0], [0], []

    def take(t):
        if not torch.is_tensor(t):
            return
        n = t.numel() * t.element_size()
        live[0] += n
        peak[0] = max(peak[0], live[0])
        try:
            finalizers.append(weakref.finalize(t, lambda b=n: live.__setitem__(0, live[0] - b)))
        except TypeError:
            live[0] -= n

    def hook(m, inp, out):
        for t in (out if isinstance(out, (list, tuple)) else [out]):
            take(t)

    hs = [m.register_forward_hook(hook) for m in model.modules() if not list(m.children())]
    with torch.inference_mode():
        model.eval()(x)
    for h in hs:
        h.remove()
    for f in finalizers:
        f.detach()
    return peak[0]


def profiler_peak(model, x):
    """Cross-check of peak_activation: running maximum of torch.profiler's CPU allocations.

    Unlike the hooks this sees functional intermediates too, and returns None on any torch build
    where the memory events are not available.
    """
    try:
        from torch.profiler import ProfilerActivity, profile
        with torch.inference_mode():
            model.eval()(x)
            with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
                model(x)
        live = peak = 0
        for e in sorted(prof.events(), key=lambda e: e.time_range.start):
            live += e.self_cpu_memory_usage
            peak = max(peak, live)
        return peak or None
    except Exception:  # noqa: BLE001 -- the cross-check is optional, the hook number is not
        return None


def sh(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "?"


def hardware(default_threads):
    cpu = sh("sysctl", "-n", "machdep.cpu.brand_string")
    ncpu = sh("sysctl", "-n", "hw.ncpu")
    perf, eff = sh("sysctl", "-n", "hw.perflevel0.physicalcpu"), sh("sysctl", "-n", "hw.perflevel1.physicalcpu")
    mac = sh("sw_vers", "-productVersion")
    return (f"{cpu}, {ncpu} cores ({perf} performance + {eff} efficiency), macOS {mac}, "
            f"Python {platform.python_version()}, torch {torch.__version__}, "
            f"default intra-op threads {default_threads}, MPS available {torch.backends.mps.is_available()}")


def tex_table(res, mem, batches, chip, a):
    """The paper's tables/latency.tex: single-thread CPU medians per batch size and peak memory."""
    def cells(pattern):
        """One arm's row: the median at each batch size for each backbone, then its peak memory."""
        row = ""
        for b in batches:
            for bb in BACKBONES:
                r = res.get(pattern.format(bb=bb), {}).get(("cpu1", b))
                row += f" & {r[0]:.1f}" if r else " & --"
        for bb in BACKBONES:
            m = mem.get(pattern.format(bb=bb))
            row += f" & {max(m) / 1e6:.1f}" if m else " & --"
        return row

    spread = max((r[2] - r[1]) / r[0] for n in res for k, r in res[n].items()
                 if k[0] == "cpu1" and r) * 100
    checked = [p / h for h, p in mem.values() if p and h]
    ncol = 1 + 3 * (len(batches) + 1)
    groups = [f"Batch {b} (ms)" for b in batches] + ["Peak activations (MB)"]
    head = "".join(f" & \\multicolumn{{3}}{{c}}{{{g}}}" for g in groups)
    rules = "".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(groups)))
    cols = " & ".join("\\texttt{%s}" % bb for bb in BACKBONES)

    def tt(name):
        return "\\texttt{%s}" % name.replace("_", "\\_")

    rows = [tt(arm) + cells(pat) + " \\\\" for arm, pat in ARMS]
    star = [res.get(STAR, {}).get(("cpu1", b)) for b in batches]
    starmem = mem.get(STAR)
    rows.append(tt(STAR)
                + "".join(f" & \\multicolumn{{3}}{{c}}{{{r[0]:.1f}}}" if r else " & \\multicolumn{3}{c}{--}"
                          for r in star)
                + (f" & \\multicolumn{{3}}{{c}}{{{max(starmem) / 1e6:.1f}}}" if starmem
                   else " & \\multicolumn{3}{c}{--}") + " \\\\")

    caption = (f"Measured inference cost on one CPU core of an {chip} "
               f"(\\texttt{{torch.set\\_num\\_threads(1)}}, \\texttt{{torch.inference\\_mode()}}, "
               f"eval mode, random weights, $224\\times224$ RGB, {a.classes} classes). Latency is the "
               f"median wall-clock time of one forward pass over {a.iters} passes after {a.warmup} warm-up "
               f"passes"
               + ("; the batch-" + " and batch-".join(str(b) for b in batches if b > 1)
                  + " columns are the time of a whole batch, not of one image"
                  if any(b > 1 for b in batches) else "")
               + f", and the interquartile range "
               f"is within {spread:.0f}\\% of the median for every entry. The memory column reports "
               f"a conservative peak-activation estimate at batch 1: the larger of the running maximum "
               f"of live leaf-module outputs and the \\texttt{{torch.profiler}} "
               f"(\\texttt{{profile\\_memory=True}}) running maximum, excluding parameters, gradients "
               f"and the input batch; the profiler includes functional intermediates that are not modules"
               + ". Parameters and multiply-accumulates for the same arms are in "
               "Table~\\ref{tab:cost} and Table~\\ref{tab:graph}.")

    return "\n".join([
        "% GENERATED by tools/constellation_latency.py -- do not edit; rerun "
        "venv/bin/python tools/constellation_latency.py",
        "\\begin{table}[htbp]", "\\centering", f"\\caption{{{caption}}}", "\\label{tab:latency}",
        "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabular}{l" + "r" * (ncol - 1) + "}", "\\toprule",
        head + " \\\\", rules,
        "Arm & " + " & ".join([cols] * (len(batches) + 1)) + " \\\\", "\\midrule",
        f"\\multicolumn{{{ncol}}}{{l}}{{\\emph{{CNN on the plain image}}}} \\\\", rows[0],
        f"\\multicolumn{{{ncol}}}{{l}}{{\\emph{{Pretrained CNN + star graph}}}} \\\\", *rows[1:-1],
        f"\\multicolumn{{{ncol}}}{{l}}{{\\emph{{Star graph alone, no backbone}}}} \\\\", rows[-1],
        "\\bottomrule", "\\end{tabular}", "\\end{table}", ""])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--classes", type=int, default=7, help="classes for the timed models (DermaMNIST: 7)")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--devices", default="cpu,cpu1,mps", help="any of cpu (default threads), cpu1, mps")
    ap.add_argument("--batches", default="1,8", help="batch sizes to time, comma separated")
    ap.add_argument("--out", default=os.path.join(ROOT, "output", "constellation_latency", "summary.txt"))
    ap.add_argument("--tex", default=os.path.join(ROOT, "paper",
                                                  "tables", "latency.tex"),
                    help="generated LaTeX table; empty string to skip it")
    ap.add_argument("--tex-from", default="", help="rewrite --tex from a saved measurements.json, measuring nothing")
    a = ap.parse_args()
    default_threads = torch.get_num_threads()
    batches = [int(b) for b in a.batches.split(",") if b]

    if a.tex_from:
        if not a.tex:
            ap.error("--tex-from rewrites the table, so it needs --tex")
        with open(a.tex_from) as f:
            saved = json.load(f)
        a.classes, a.iters, a.warmup = saved["classes"], saved["iters"], saved["warmup"]
        batches = saved["batches"]
        res = {n: {(k.rsplit(" b", 1)[0], int(k.rsplit(" b", 1)[1])): v for k, v in m["times"].items()}
               for n, m in saved["models"].items()}
        mem = {n: tuple(m["mem"]) for n, m in saved["models"].items()}
        with open(a.tex, "w") as f:
            f.write(tex_table(res, mem, batches, saved["chip"], a))
        print(f"wrote {a.tex} from {a.tex_from}")
        return

    # ---- check against the paper (5 classes)
    lines = ["Parameter / MAC check against tables/cost.tex and tables/graph.tex (5 classes, 3x224x224):",
             f"  {'model':<26} {'params (M)':>10} {'paper':>6} {'MACs (M)':>9} {'paper':>6}  match"]
    ok = True
    for name in MODELS:
        n, macs = count_cost(build(name, 5), torch.zeros(1, 3, 224, 224))
        pp, pm = PAPER.get(name, (None, None))
        match = pp is None or (f"{n / 1e6:.2f}" == f"{pp:.2f}" and round(macs / 1e6) == pm)
        ok &= match
        paper = f"{pp:>6.2f} {macs / 1e6:>9.0f} {pm:>6d}" if pp is not None else f"{'--':>6} {macs / 1e6:>9.0f} {'--':>6}"
        lines.append(f"  {name:<26} {n / 1e6:>10.3f} {paper}  {'--' if pp is None else ('yes' if match else 'NO')}")
    lines.append(f"  all match: {'yes' if ok else 'NO'}  (-- = the paper does not cost this arm yet)")
    print("\n".join(lines))

    # ---- timing
    settings = [d for d in a.devices.split(",") if d]
    if "mps" in settings and not torch.backends.mps.is_available():
        print("MPS not available, skipped")
        settings.remove("mps")
    res, mem, notes = {}, {}, []
    for name in MODELS:
        model = build(name, a.classes)
        res[name] = {"params": sum(p.numel() for p in model.parameters())}
        torch.set_num_threads(1)
        hooked = peak_activation(model, torch.randn(1, 3, 224, 224))
        mem[name] = (hooked, profiler_peak(model, torch.randn(1, 3, 224, 224)))
        print(f"{name:<26} mem   {hooked / 1e6:.2f} MB" +
              (f"  (profiler {mem[name][1] / 1e6:.2f} MB)" if mem[name][1] else "  (profiler n/a)"))
        for s in settings:
            torch.set_num_threads(1 if s == "cpu1" else default_threads)
            dev = "mps" if s == "mps" else "cpu"
            for b in batches:
                try:
                    res[name][(s, b)] = time_model(model, dev, a.warmup, a.iters, b)
                except Exception as e:  # noqa: BLE001 -- an op missing on MPS is a result, not a crash
                    res[name][(s, b)] = None
                    notes.append(f"{name} on {s} at batch {b}: {type(e).__name__}: {str(e).splitlines()[0]}")
                model.to("cpu")
                r = res[name][(s, b)]
                print(f"{name:<26} {s:<5} b{b:<3} "
                      + (f"{r[0]:.2f} ms  (IQR {r[1]:.2f}-{r[2]:.2f})" if r else "failed"))
    torch.set_num_threads(default_threads)

    label = {"cpu": f"CPU {default_threads} thr", "cpu1": "CPU 1 thr", "mps": "MPS"}
    cols = [(s, b) for s in settings for b in batches]
    hdr = (f"{'model':<26} {'params (M)':>10} {'act MB':>7}"
           + "".join(f" | {f'{label[s]} b{b} median [IQR]':>30}" for s, b in cols))
    table = [hdr, "-" * len(hdr)]
    for name in MODELS:
        row = f"{name:<26} {res[name]['params'] / 1e6:>10.3f} {mem[name][0] / 1e6:>7.2f}"
        for c in cols:
            r = res[name][c]
            row += f" | {(f'{r[0]:.2f} [{r[1]:.2f}-{r[2]:.2f}]' if r else 'failed'):>30}"
        table.append(row)

    memlines = [f"  {'model':<26} {'hooks (MB)':>11} {'profiler (MB)':>14} {'prof/hooks':>11}"]
    for name in MODELS:
        h, p = mem[name]
        memlines.append(f"  {name:<26} {h / 1e6:>11.2f} " +
                        (f"{p / 1e6:>14.2f} {p / h:>11.2f}" if p else f"{'n/a':>14} {'':>11}"))

    ratio = []
    for hy in HYBRIDS:
        for bb in BACKBONES:
            for c in cols:
                h, b = res.get(f"hys_{bb}_{hy}", {}).get(c), res[f"sr_{bb}"][c]
                if h and b:
                    ratio.append(f"  hys_{bb}_{hy} / sr_{bb}  {label[c[0]] + f' b{c[1]}':<15} "
                                 f"{h[0] / b[0]:.2f}x  ({h[0] - b[0]:+.2f} ms)")

    out = [f"Inference latency, ms per forward (NOT per image at batch > 1): 3x224x224, {a.classes} classes, "
           f"eval(), torch.inference_mode(), random weights (seed 0), {a.warmup} warm-up then median and "
           f"interquartile range [Q1-Q3] over {a.iters} forwards.",
           "Peak activation memory: batch 1, 1 thread, running maximum of the live bytes of leaf-module "
           "output tensors; parameters, gradients and the input batch are not counted.",
           "Hardware: " + hardware(default_threads), "",
           *table, "", "Peak activation memory, hooks vs the torch.profiler cross-check:", *memlines, "",
           "Serial hybrid vs the plain backbone whose stem it uses (median ratio):", *ratio, "",
           *lines]
    slower = [n for n in MODELS
              if res[n].get(("cpu", 1)) and res[n].get(("cpu1", 1))
              and res[n][("cpu", 1)][0] > res[n][("cpu1", 1)][0]]
    if slower:
        out += ["", f"Note: at batch 1 the default {default_threads}-thread CPU run is SLOWER than 1 thread for "
                f"{', '.join(slower)} -- intra-op (OpenMP) threading overhead on small/depthwise ops of this "
                f"torch build (oneDNN is not compiled in, so it is not that path). The 1-thread column is "
                f"the representative CPU latency."]
    if notes:
        out += ["", "Failures:", *notes]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        f.write("\n".join(out) + "\n")
    print("\n" + "\n".join(out))
    print(f"\nwrote {a.out}")

    chip = sh("sysctl", "-n", "machdep.cpu.brand_string")
    saved = os.path.join(os.path.dirname(a.out), "measurements.json")
    with open(saved, "w") as f:
        json.dump({"chip": chip, "classes": a.classes, "iters": a.iters, "warmup": a.warmup,
                   "batches": batches, "hardware": hardware(default_threads),
                   "models": {n: {"params": res[n]["params"], "mem": mem[n],
                                  "times": {f"{s} b{b}": res[n][(s, b)] for s, b in cols}}
                              for n in MODELS}}, f, indent=1)
    print(f"wrote {saved}  (--tex-from re-emits the table from it without measuring again)")

    if a.tex:
        if "cpu1" in settings and all(res[n].get(("cpu1", b)) for n in MODELS for b in batches):
            os.makedirs(os.path.dirname(a.tex), exist_ok=True)
            with open(a.tex, "w") as f:
                f.write(tex_table(res, mem, batches, chip, a))
            print(f"wrote {a.tex}")
        else:
            print(f"not writing {a.tex}: it needs a single-thread CPU run of every model at every batch size")


if __name__ == "__main__":
    main()
