"""
kan_realdata_figures.py — per-dataset view of the measured-data results (revision: Reviewer 1
comment 6, Reviewer 2 minor 2).

For each of the five datasets it plots, against N/P,
  top     the fit ratio (training RMSE / validation RMSE) of KANs and same-size MLPs
  bottom  the absolute training and validation RMSE behind that ratio, so that a ratio
          near 1 can be read together with the size of both errors
using runs without injected noise. Values are medians over seeds and widths in
factor-of-two N/P bins, with the interquartile range shaded; training errors below 1e-3
(memorised training sets) are drawn at the bottom of the axis.

Usage
    python kan_realdata_figures.py analysis/realdata_runs.csv --out figures
"""
import argparse
import os

import numpy as np
import pandas as pd

DATASETS = ["airfoil", "ccpp", "concrete", "energy", "yacht"]
TITLES = {"airfoil": "Airfoil", "ccpp": "CCPP", "concrete": "Concrete", "energy": "Energy", "yacht": "Yacht"}
BINS = 2.0 ** np.arange(-6, 7)            # factor-of-two bins, 1/64 to 64
FLOOR = 1e-3                              # training errors below this are drawn on the axis
STYLE = {"KAN": ("#0072B2", "o", "-"), "MLP": ("#555555", "s", "--")}


def binned(d, cols):
    d = d.assign(b=pd.cut(d.np_ratio, BINS))
    g = d.groupby("b", observed=True)
    out = g[cols].median()
    out["x"] = g.np_ratio.apply(lambda v: float(np.exp(np.log(v).mean())))
    out["n"] = g.size()
    for c in cols:
        out[c + "_q1"], out[c + "_q3"] = g[c].quantile(0.25), g[c].quantile(0.75)
    return out[out.n >= 3]


def table(r):
    """Per-dataset medians in the same bins, written next to the figure for the text."""
    rows = []
    for ds in DATASETS:
        for m in ["kan", "mlp"]:
            d = r[(r.dataset == ds)].rename(columns={f"{m}_train": "train", f"{m}_val": "val",
                                                       f"{m}_test": "test", f"{m}_fit": "fit"})
            b = binned(d, ["fit", "train", "val", "test"])
            for idx, row in b.iterrows():
                rows.append(dict(dataset=ds, model=m.upper(), np_bin=str(idx), np_ratio=row.x, runs=int(row.n),
                                 fit=row.fit, train=row.train, val=row.val, test=row.test))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--noise", type=float, default=0.0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "font.family": "sans-serif",
                         "font.sans-serif": ["Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
                         "mathtext.fontset": "custom", "mathtext.rm": "sans", "mathtext.it": "sans:italic",
                         "mathtext.bf": "sans:bold", "pdf.fonttype": 42, "ps.fonttype": 42})
    r = pd.read_csv(a.runs)
    r = r[(r.noise == a.noise) & ~r.diverged]
    tab = table(r)
    tab.to_csv(os.path.join(a.out, "realdata_per_dataset.csv"), index=False)

    fig, axes = plt.subplots(2, 5, figsize=(7.0, 3.7), sharex="col")
    for j, ds in enumerate(DATASETS):
        d = r[r.dataset == ds]
        top, bot = axes[0, j], axes[1, j]
        for m in ["KAN", "MLP"]:
            col, mk, ls = STYLE[m]
            dm = d.rename(columns={f"{m.lower()}_train": "train", f"{m.lower()}_val": "val",
                                   f"{m.lower()}_fit": "fit"})
            b = binned(dm, ["fit", "train", "val"])
            top.plot(b.x, b.fit, color=col, marker=mk, ls=ls, lw=1.3, ms=3.5, label=m)
            top.fill_between(b.x, b.fit_q1, b.fit_q3, color=col, alpha=0.15, lw=0)
            bot.plot(b.x, b.val, color=col, marker=mk, ls=ls, lw=1.3, ms=3.5, label=f"{m} validation")
            bot.fill_between(b.x, b.val_q1, b.val_q3, color=col, alpha=0.15, lw=0)
            bot.plot(b.x, np.maximum(b.train, FLOOR), color=col, marker=mk, ls=ls, lw=1.0, ms=3.5, mfc="white",
                     label=f"{m} training")
        top.axhline(1, color="k", lw=0.6, ls=":")
        top.set_ylim(-0.05, 1.15)
        top.set_title(TITLES[ds], fontsize=8.5)
        bot.set_yscale("log")
        bot.set_ylim(FLOOR * 0.8, 2)
        for ax in (top, bot):
            ax.set_xscale("log")
            ax.axvline(1, color="#999999", lw=0.5, ls="-", zorder=0)
        bot.set_xlabel("N/P")
        if j:
            top.set_yticklabels([])
            bot.set_yticklabels([])
    axes[0, 0].set_ylabel("fit ratio\n(train / validation RMSE)")
    axes[1, 0].set_ylabel("RMSE (units of std(y))")
    h, l = axes[1, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=0.6, h_pad=0.6)
    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(a.out, f"fig7_realdata_per_dataset.{ext}"), dpi=300, bbox_inches="tight")
    print("Saved", os.path.join(a.out, "fig7_realdata_per_dataset.pdf"))


if __name__ == "__main__":
    main()
