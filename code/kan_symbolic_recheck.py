"""
kan_symbolic_recheck.py — symbolic accuracy versus formula recovery (Reviewer 2, minor 4).

For every run of the symbolic-recovery experiment (followup_h3.jsonl) this script
  1. computes R^2 of the symbolic formula directly, 1 - MSE / Var(y_test), with the
     variance of the regenerated clean test targets (no RMSE proxy);
  2. checks whether the formula has the true structure: the pruned graph has the
     true minimal shape (hidden nodes that do not reach the output are ignored), every
     active edge carries a function of the right class,
     and the frequency of every sine or cosine is within 5% of pi.
Function classes: sin and cos are one class (they differ by a phase shift);
x^2, exp, sqrt and the identity x each form their own class.

Usage
    python kan_symbolic_recheck.py followup_h3.jsonl --out symbolic_recheck.csv
"""
import argparse
import ast
import json
import math

import numpy as np
import sympy as sp
import pandas as pd
import torch

import kan_sweep as S
import kan_followup  # noqa: F401  (registers the norm3 and additive3 targets)

TRIG = {"sin", "cos"}
# true pruned structure: pruned width, then per hidden node the class on each input edge
# and the class on the outer edge. Hidden nodes may appear in any order.
TRUTH = {
    "exp_sin_sq": ([2, 1, 1], [(("trig", "x^2"), "exp")]),
    "additive3": ([3, 1, 1], [(("trig", "x^2", "exp"), "x")]),
    "norm3": ([2, 1, 1], [(("x^2", "x^2"), "sqrt")]),
    "product": ([2, 2, 1], [(("x", "x"), "x^2"), (("x", "x"), "x^2")]),
}
TRIG_INPUT = {"exp_sin_sq": "x_1", "additive3": "x_1"}   # the input inside sin(pi x)


def cls(f):
    return "trig" if f in TRIG else f


def structure_ok(func, width_pruned, edges):
    """Compare the graph that reaches the output with the true one. A hidden node counts only
    if its outer edge and at least one inner edge are non-zero; dead nodes left by pruning are
    ignored, as they do not appear in the formula."""
    w, truth = TRUTH[func]
    inner, outer = edges[0], edges[1][0]          # inner[hidden][input], outer[hidden]
    live = [h for h in range(len(outer)) if outer[h] != "0" and any(f != "0" for f in inner[h])]
    got = sorted((tuple(cls(f) for f in inner[h]), cls(outer[h])) for h in live)
    return got == sorted(truth)


def frequency_ok(func, formula):
    """Every sine or cosine of the periodic input has frequency within 5% of pi."""
    if func not in TRIG_INPUT:
        return True
    x = sp.Symbol(TRIG_INPUT[func])
    try:
        expr = sp.sympify(formula)
    except Exception:
        return False
    args = [t.args[0] for t in expr.atoms(sp.sin, sp.cos) if x in t.args[0].free_symbols]
    if not args:
        return False
    for a in args:
        c = sp.diff(a, x)
        if c.free_symbols or abs(abs(float(c)) - math.pi) / math.pi > 0.05:
            return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("h3")
    ap.add_argument("--out", default="symbolic_recheck.csv")
    ap.add_argument("--fig", default=None, help="folder for the two-panel figure")
    a = ap.parse_args()
    rows, var_cache = [], {}
    for line in open(a.h3):
        r = json.loads(line)
        if not r.get("ok"):
            continue
        key = (r["func"], r["n"], r["seed"])
        if key not in var_cache:
            d = S.make_data(r["func"], r["n"], 0.0, r["seed"])
            var_cache[key] = float(torch.var(d["y_te"], unbiased=False))
        row = dict(func=r["func"], n=r["n"], grid=r["grid"], noise=r["noise"], seed=r["seed"],
                   np_ratio=r["np_ratio"], recovered_proxy=bool(r.get("recovered")))
        st = r.get("symbolic_test")
        row["r2"] = 1 - st ** 2 / var_cache[key] if st is not None and math.isfinite(st) else float("nan")
        if r.get("stage_reached") == "formula":
            edges, wp = (ast.literal_eval(v) if isinstance(v, str) else v
                         for v in (r["edge_functions"], r["width_pruned"]))
            row["structure"] = structure_ok(r["func"], wp, edges)
            row["frequency"] = frequency_ok(r["func"], r["formula"])
        else:
            row["structure"] = row["frequency"] = False
        row["accurate"] = bool(row["r2"] >= 0.999) if not math.isnan(row["r2"]) else False
        row["recovered"] = row["accurate"] and row["structure"] and row["frequency"]
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    pd.set_option("display.width", 160)
    print("Agreement of the old RMSE proxy with direct R^2 >= 0.999:",
          f"{(df.recovered_proxy == df.accurate).mean():.3f}")
    for col in ["accurate", "recovered"]:
        print(f"\nFraction {col} by function and noise level")
        print(df.pivot_table(index="func", columns="noise", values=col, aggfunc="mean").round(2))
    print("\nAccurate formulas with the wrong structure, by function:")
    print(df[df.accurate & ~df.recovered].groupby("func").size())
    if a.fig:
        figure(a.out, a.fig)



def figure(csv, out):
    """Two panels: symbolic accuracy (R^2 >= 0.999) and formula recovery (accuracy plus structure),
    against N/P of the unpruned network, additive and composite functions pooled."""
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "font.family": "sans-serif",
                         "font.sans-serif": ["Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
                         "mathtext.fontset": "custom", "mathtext.rm": "sans", "mathtext.it": "sans:italic",
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    style = {0.0: ("#000000", "o"), 0.05: ("#56B4E9", "s"), 0.1: ("#E69F00", "^"), 0.2: ("#D55E00", "D")}
    d = pd.read_csv(csv)
    d = d[d.func.isin(["additive3", "exp_sin_sq"])].copy()
    bins = [0, 0.5, 1, 2, 4, 100]
    d["bin"] = pd.cut(d.np_ratio, bins)
    centres = {iv: float(np.sqrt(max(iv.left, 0.2) * min(iv.right, 16))) for iv in d.bin.cat.categories}
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.9), sharey=True)
    for ax, col, title in zip(axes, ["accurate", "recovered"],
                              [r"(a) symbolic accuracy, $R^2 \geq 0.999$", "(b) formula recovery"]):
        for nz, (c, mk) in style.items():
            s = d[d.noise == nz].groupby("bin", observed=True)[col].mean()
            ax.plot([centres[b] for b in s.index], s.values, color=c, marker=mk, ms=4.5, lw=1.3,
                    label="clean" if nz == 0 else f"{nz}")
        ax.set_xscale("log")
        ax.set_xticks([0.3, 0.5, 1, 2, 4, 8], ["0.3", "0.5", "1", "2", "4", "8"])
        ax.minorticks_off()
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel("training points per parameter, N/P")
        ax.set_title(title, fontsize=9, loc="left")
    axes[0].set_ylabel("fraction of runs")
    axes[1].legend(title="noise level", fontsize=7, title_fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(out, f"fig_symbolic_recovery.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
