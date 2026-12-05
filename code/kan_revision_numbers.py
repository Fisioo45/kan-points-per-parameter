"""
kan_revision_numbers.py — the remaining thresholds of the paper, recomputed with the single rule of
kan_thresholds.py (Reviewer 2, major 2): per-cell medians over seeds, 4 log bins per decade, crossing
by log-linear interpolation between geometric bin centres, bootstrap over functions or datasets.

  * second implementation (efficient-kan vs pykan vs MLP), absorption A = 0.9, sigma in {0.1, 0.4},
    cells where both KAN implementations fit the clean function
  * measured data: fit ratio 0.9 for KANs and MLPs, pooled and per added-noise level and per dataset

Usage
    python kan_revision_numbers.py --effkan analysis/effkan_runs.csv --realdata analysis/realdata_runs.csv
"""
import argparse

import numpy as np
import pandas as pd

import kan_thresholds as T


def boot(d, unit, level, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    units = sorted(d[unit].unique())
    b = [T.crossing(pd.concat([d[d[unit] == u] for u in rng.choice(units, len(units))]), level)
         for _ in range(n_boot)]
    return np.nanpercentile(b, [2.5, 97.5])


def effkan(path):
    r = pd.read_csv(path)
    r = r[~r.diverged.astype(bool)]
    keys = ["func", "width", "n", "grid", "noise"]
    c = r.groupby(keys, as_index=False).agg(np_ratio=("np_ratio", "first"),
                                             **{k: (k, "median") for k in
                                                ["eff_final_test", "pykan_final_test", "eff_absorb",
                                                 "pykan_absorb", "mlp_absorb"]})
    clean = c[c.noise == 0].set_index(["func", "width", "n", "grid"])
    ok = clean[(clean.eff_final_test < 0.1) & (clean.pykan_final_test < 0.1)].index
    c = c[c.set_index(["func", "width", "n", "grid"]).index.isin(ok) & c.noise.isin([0.1, 0.4])]
    out = [f"efficient-kan check: {len(ok)} cells where both implementations fit the clean function"]
    for col, name in [("eff_absorb", "efficient-kan"), ("pykan_absorb", "pykan"), ("mlp_absorb", "MLP")]:
        d = c.assign(value=c[col]).dropna(subset=["value"])
        x = T.crossing(d, 0.9)
        lo, hi = boot(d, "func", 0.9)
        out.append(f"  {name}: A = 0.9 at N/P = {x:.2f} (95% bootstrap over functions {lo:.2f}-{hi:.2f})")
    return "\n".join(out)


def realdata(path):
    r = pd.read_csv(path)
    out = ["measured data: N/P at which the median fit ratio reaches 0.9 (cells: dataset, width, N, G, noise)"]
    keys = ["dataset", "hidden", "n", "grid", "noise"]
    for model, col in [("KAN", "kan_fit"), ("MLP", "mlp_fit")]:
        rr = r[~r.diverged] if model == "KAN" else r
        c = rr.groupby(keys, as_index=False).agg(np_ratio=("np_ratio", "first"), value=(col, "median"))
        x = T.crossing(c, 0.9)
        lo, hi = boot(c, "dataset", 0.9)
        per_noise = ", ".join(f"sigma {nz}: {T.crossing(c[c.noise == nz], 0.9):.1f}" for nz in sorted(c.noise.unique()))
        per_ds = ", ".join(f"{ds} {T.crossing(c[c.dataset == ds], 0.9):.1f}" for ds in sorted(c.dataset.unique()))
        out.append(f"  {model}: pooled {x:.1f} (95% bootstrap over datasets {lo:.1f}-{hi:.1f}); {per_noise}")
        out.append(f"       per dataset (noise pooled): {per_ds}")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--effkan")
    ap.add_argument("--realdata")
    ap.add_argument("--out")
    a = ap.parse_args()
    txt = []
    if a.effkan:
        txt.append(effkan(a.effkan))
    if a.realdata:
        txt.append(realdata(a.realdata))
    txt = "\n\n".join(txt)
    print(txt)
    if a.out:
        open(a.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
