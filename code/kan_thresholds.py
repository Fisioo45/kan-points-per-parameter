"""
kan_thresholds.py — one rule for every threshold in the paper (revision, Reviewer 2 major 2).

Rule, applied identically to KANs and MLPs
  sample     core-sweep cells (function at its own width, N, G) in which the KAN fits the
             clean function (median clean test RMSE < 0.1), noise sigma in {0.1, 0.2, 0.4};
             the SAME cells for both models
  statistic  per-cell median over seeds of the chosen metric (final checkpoint unless stated)
  curve      medians of the cell values in fixed logarithmic N/P bins (4 per decade)
  crossing   first N/P at which the binned median reaches the level, by log-linear
             interpolation between the geometric centres of neighbouring bins
  interval   bootstrap over functions (whole functions resampled, 2000 times)

Usage
    python kan_thresholds.py analysis/runs.csv --out thresholds.txt
"""
import argparse

import numpy as np
import pandas as pd

import kan_sweep as S

BINS = np.logspace(-2, 3, 21)          # 4 bins per decade
SIGMAS = (0.1, 0.2, 0.4)


def load_cells(runs_csv, metric="absorb", variant="final"):
    r = pd.read_csv(runs_csv)
    own = {f: "-".join(map(str, v[2])) for f, v in S.FUNCTIONS.items()}
    r = r[r.width == r.func.map(own)]                               # core sweep only
    keys = ["func", "width", "n", "grid", "noise", "model", "variant"]
    cells = r.groupby(keys, as_index=False).agg(np_ratio=("np_ratio", "first"), value=(metric, "median"),
                                                test=("test", "median"))
    clean = cells[(cells.model == "KAN") & (cells.variant == "final") & (cells.noise == 0)]
    ok = clean[clean.test < 0.1][["func", "width", "n", "grid"]]
    cells = cells.merge(ok, on=["func", "width", "n", "grid"])
    return cells[(cells.variant == variant) & (cells.noise.isin(SIGMAS))]


def binned(d):
    d = d.assign(b=pd.cut(d.np_ratio, BINS))
    g = d.groupby("b", observed=True).agg(med=("value", "median"), x=("np_ratio", lambda v: np.exp(np.log(v).mean())))
    return g.dropna()


def crossing(d, level):
    g = binned(d)
    xs, ys = g.x.to_numpy(), g.med.to_numpy()
    for i in range(len(xs)):
        if ys[i] >= level:
            if i == 0:
                return float(xs[0])
            t = (level - ys[i - 1]) / (ys[i] - ys[i - 1])
            return float(np.exp(np.log(xs[i - 1]) + t * (np.log(xs[i]) - np.log(xs[i - 1]))))
    return float("nan")


def report(cells, level=0.9, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    funcs = sorted(cells.func.unique())
    out = [f"Crossing of the median at {level}; {cells[['func','n','grid']].drop_duplicates().shape[0]} cells, "
           f"sigma in {SIGMAS}, same cells for both models.", ""]
    for model in ["KAN", "MLP"]:
        d = cells[cells.model == model]
        pooled = crossing(d, level)
        per = {f: crossing(d[d.func == f], level) for f in funcs}
        boot = []
        for _ in range(n_boot):
            pick = rng.choice(funcs, size=len(funcs), replace=True)
            dd = pd.concat([d[d.func == f] for f in pick])
            boot.append(crossing(dd, level))
        lo, hi = np.nanpercentile(boot, [2.5, 97.5])
        per_txt = ", ".join(f"{f} {v:.2f}" for f, v in per.items())
        out.append(f"{model}: pooled N/P = {pooled:.2f} (95% bootstrap over functions {lo:.2f}-{hi:.2f}); "
                   f"median of per-function crossings {np.nanmedian(list(per.values())):.2f}")
        out.append(f"   per function: {per_txt}")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("--metric", default="absorb")
    ap.add_argument("--level", type=float, default=0.9)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    txt = []
    for variant in ["final", "early"]:
        cells = load_cells(a.runs, a.metric, variant)
        txt.append(f"=== {a.metric}, {variant} checkpoint ===\n" + report(cells, a.level))
    txt = "\n\n".join(txt)
    print(txt)
    if a.out:
        open(a.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
