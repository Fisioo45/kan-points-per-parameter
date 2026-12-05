"""
kan_revision_analyze.py — tables, thresholds and figures for the revision runs (kan_revision.py).

Stage 'transfer' (Reviewer 2, major 1). For each configuration a KAN (LBFGS) and a parameter-
matched MLP (AdamW) are trained on the same inputs from the same initialisation with clean
labels and with labels carrying noise eps (sigma = 0.1, 0.4). The noise-transfer coefficient
    beta = <f_sigma - f_0, eps> / <eps, eps>          (training points)
is 0 when training ignores the noise and 1 when the network copies it. For a linear smoother
with hat matrix H it equals tr(H)/N, the effective degrees of freedom per training point, so
beta * N/P is the fraction of the P parameters that the fit effectively uses.

Thresholds follow kan_thresholds.py exactly (same cells for both models: the KAN fits the clean
function, median clean test RMSE < 0.1; 4 log bins per decade; log-linear interpolation between
bin centres; bootstrap over functions), with the crossing taken where the binned median of beta
falls to the level.

Usage
    python kan_revision_analyze.py transfer revision_transfer.jsonl --out analysis_transfer
    python kan_revision_analyze.py gridext revision_gridext.jsonl --out analysis_gridext
    python kan_revision_analyze.py optim revision_optim.jsonl --transfer revision_transfer.jsonl --out analysis_optim
    python kan_revision_analyze.py depth revision_depth.jsonl --out analysis_depth
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

import kan_thresholds as T

STYLE = {"KAN": ("#0072B2", "o", "-"), "MLP": ("#555555", "s", "--")}
MODEL = {"KAN-LBFGS": "KAN", "MLP-AdamW": "MLP", "KAN-AdamW": "KAN", "MLP-LBFGS": "MLP"}
FIELDS = ["beta", "rho", "delta_test_rmse", "test", "train", "val", "absorb", "signal_err_train",
          "step", "evals", "sec"]


def load(path):
    rows = []
    for line in open(path):
        r = json.loads(line)
        if not r.get("ok"):
            continue
        base = dict(func=r["func"], n=r["n"], grid=r["grid"], seed=r["seed"],
                    width="-".join(map(str, r["width"])), depth=len(r["width"]) - 2, np_ratio=r["np_ratio"])
        for combo, res in r["results"].items():
            arch, opt = combo.split("-")
            for s in ["0.1", "0.4"]:
                key = f"sigma{s}"
                if key not in res:
                    continue
                for variant in ["final", "early"]:
                    m = res[key].get(variant)
                    if m is None:
                        continue
                    rows.append(dict(base, combo=combo, model=arch, opt=opt, noise=float(s), variant=variant,
                                     clean_final_test=res.get("clean_final_test"),
                                     diverged=bool((res.get("diverged") or {}).get(s)),
                                     **{f: m.get(f) for f in FIELDS}))
    return pd.DataFrame(rows)


def cells(df, kan_combo="KAN-LBFGS"):
    """Per-cell medians over seeds; keep cells where the reference KAN fits the clean function."""
    keys = ["func", "width", "depth", "n", "grid", "noise", "combo", "model", "opt", "variant"]
    c = df[~df.diverged].groupby(keys, as_index=False).agg(
        np_ratio=("np_ratio", "first"), **{f: (f, "median") for f in FIELDS},
        clean=("clean_final_test", "median"), seeds=("seed", "nunique"))
    ref = c[(c.combo == kan_combo) & (c.variant == "final")].drop_duplicates(["func", "width", "n", "grid"])
    ok = ref[ref.clean < 0.1][["func", "width", "n", "grid"]]
    return c.merge(ok, on=["func", "width", "n", "grid"])


def crossing_down(d, level):
    """First N/P at which the binned median of beta falls to `level` (same rule as kan_thresholds)."""
    return T.crossing(d.assign(value=-d.beta), -level)


def thresholds(c, level, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for (combo, variant), d in c.groupby(["combo", "variant"]):
        funcs = sorted(d.func.unique())
        pooled = crossing_down(d, level)
        # a function counts only if its curve spans at least 3 bins and starts above the level;
        # otherwise its crossing is censored (reported as '<x') and left out of the median
        per, cens = {}, {}
        for f in funcs:
            g = T.binned(d[d.func == f].assign(value=-d[d.func == f].beta))
            if len(g) < 3 or -g.med.iloc[0] <= level:
                cens[f] = float(g.x.iloc[0]) if len(g) else float("nan")
            else:
                per[f] = crossing_down(d[d.func == f], level)
        boot = [crossing_down(pd.concat([d[d.func == f] for f in rng.choice(funcs, len(funcs))]), level)
                for _ in range(n_boot)]
        lo, hi = np.nanpercentile(boot, [2.5, 97.5])
        out.append(dict(combo=combo, variant=variant, level=level, pooled=pooled, lo=lo, hi=hi,
                        boot_nan=float(np.mean(np.isnan(boot))),
                        per_func_median=np.nanmedian(list(per.values())),
                        per_func=", ".join([f"{f} {v:.2f}" for f, v in per.items()]
                                           + [f"{f} <{v:.2f} (censored)" for f, v in cens.items()])))
    return pd.DataFrame(out)


def binned_table(c, col, bins=(0, 0.25, 0.5, 1, 2, 4, 8, 16, 64, np.inf)):
    c = c.assign(npb=pd.cut(c.np_ratio, bins, right=False))
    return c.pivot_table(index="npb", columns=["combo", "variant", "noise"], values=col,
                         aggfunc="median", observed=True).round(2)


def fig_transfer(c, out):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.9), sharey=True)
    for ax, variant, title in zip(axes, ["final", "early"], ["(a) final checkpoint", "(b) early-stopped"]):
        for combo in ["KAN-LBFGS", "MLP-AdamW"]:
            m = MODEL[combo]
            col, mk, ls = STYLE[m]
            d = c[(c.combo == combo) & (c.variant == variant)]
            ax.scatter(d.np_ratio, d.beta, s=5, alpha=0.18, color=col, marker=mk, lw=0)
            g = T.binned(d.assign(value=d.beta))
            q = d.assign(b=pd.cut(d.np_ratio, T.BINS)).groupby("b", observed=True).beta
            q1, q3 = q.quantile(0.25).reindex(g.index), q.quantile(0.75).reindex(g.index)
            ax.plot(g.x, g.med, color=col, marker=mk, ls=ls, lw=1.6, ms=4.5, label=m)
            ax.fill_between(g.x, q1, q3, color=col, alpha=0.15, lw=0)
        ax.axhline(0.1, color="k", lw=0.7, ls=":")
        ax.set_xscale("log")
        ax.set_xlabel("training points per parameter, N/P")
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_ylim(-0.05, 1.05)
    axes[0].set_ylabel(r"noise transfer $\beta$")
    axes[0].legend(frameon=False, loc="upper right")
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(out, f"fig1_transfer.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_beta_vs_absorb(c, out):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(3.4, 2.9))
    for combo in ["KAN-LBFGS", "MLP-AdamW"]:
        m = MODEL[combo]
        col, mk, _ = STYLE[m]
        d = c[(c.combo == combo) & (c.variant == "final")]
        ax.scatter(d.absorb, d.beta, s=8, alpha=0.5, color=col, marker=mk, lw=0, label=m)
    a = np.linspace(0, 1, 50)
    ax.plot(a, 1 - a ** 2, color="k", lw=0.8, ls="--", label=r"$\beta=1-A^2$ (projection)")
    ax.set_xlabel("noise absorption A")
    ax.set_ylabel(r"noise transfer $\beta$")
    ax.set_xlim(0, 1.3)
    ax.set_ylim(-0.05, 1.05)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(out, f"figS_beta_vs_absorption.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "font.family": "sans-serif",
                         "font.sans-serif": ["Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
                         "mathtext.fontset": "custom", "mathtext.rm": "sans", "mathtext.it": "sans:italic",
                         "mathtext.bf": "sans:bold", "pdf.fonttype": 42, "ps.fonttype": 42})


def report_transfer(path, out):
    df = load(path)
    df.to_csv(os.path.join(out, "transfer_runs.csv"), index=False)
    c = cells(df)
    c.to_csv(os.path.join(out, "transfer_cells.csv"), index=False)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    txt = [f"Runs: {df[['func','n','grid','seed']].drop_duplicates().shape[0]} jobs; "
           f"diverged trainings: {int(df[df.variant=='final'].diverged.sum())}; "
           f"cells kept (KAN fits clean, test < 0.1): {c[['func','n','grid']].drop_duplicates().shape[0]} "
           f"of {df[['func','n','grid']].drop_duplicates().shape[0]}", ""]
    for col in ["beta", "rho", "absorb", "test"]:
        txt += [f"--- median {col} by N/P bin ---", binned_table(c, col).to_string(), ""]
    c2 = c.assign(df_frac=c.beta * c.np_ratio)
    txt += ["--- beta * N/P (fraction of parameters effectively used), median by N/P bin, final ---",
            binned_table(c2[c2.variant == "final"], "df_frac").to_string(), ""]
    for level in [0.1, 0.2, 0.05]:
        th = thresholds(c, level)
        txt += [f"--- thresholds: N/P where median beta falls to {level} ---",
                th.round(2).to_string(index=False), ""]
    fin = c[c.variant == "final"]
    rs = fin[["absorb", "beta"]].corr(method="spearman").iloc[0, 1]
    dev = (fin.beta - (1 - fin.absorb ** 2))[fin.absorb <= 1]
    txt += [f"Spearman correlation of A and beta across cells (final): {rs:.3f}",
            f"beta - (1 - A^2) for cells with A <= 1 ({len(dev)} cells): median {dev.median():.3f}, "
            f"90% of |deviation| below {dev.abs().quantile(0.9):.3f}; cells with A > 1 (underfitting): "
            f"{int((fin.absorb > 1).sum())}", ""]
    w = c.pivot_table(index=["func", "n", "grid", "noise", "variant"], columns="combo", values="beta").dropna()
    w = w.join(c.drop_duplicates(["func", "n", "grid"]).set_index(["func", "n", "grid"]).np_ratio, on=["func", "n", "grid"])
    w["diff"] = w["KAN-LBFGS"] - w["MLP-AdamW"]
    w["npb"] = pd.cut(w.np_ratio, [0, 0.5, 1, 2, 4, 8, 16, np.inf], right=False)
    txt += ["--- paired KAN minus MLP beta (same cell), median and fraction KAN > MLP ---",
            w.groupby(["variant", "npb"], observed=True)["diff"].agg(
                median="median", frac_kan_higher=lambda v: (v > 0).mean(), cells="size").round(2).to_string(), ""]
    txt = "\n".join(txt)
    open(os.path.join(out, "transfer_report.txt"), "w").write(txt + "\n")
    print(txt)
    setup_mpl()
    fig_transfer(c, out)
    fig_beta_vs_absorb(c, out)




# ---------------------------------------------------------------------------
# Stage 'gridext' (Reviewer 1, comments 3-5)
# ---------------------------------------------------------------------------
FUNC_GRID = np.linspace(-1, 1, 401)


def _truth_on_grid(func, n, seed):
    """Clean target on the 401-point grid, standardised as in kan_sweep.make_data."""
    import torch
    import kan_sweep as S
    nv, fn = S.FUNCTIONS[func][0], S.FUNCTIONS[func][1]
    g = torch.Generator().manual_seed(1000 * seed + 7)
    y = fn(torch.rand(n, nv, generator=g) * 2 - 1)
    mu, sd = float(y.mean()), float(y.std())
    return ((fn(torch.tensor(FUNC_GRID, dtype=torch.float32)[:, None]).numpy().ravel() - mu) / sd)


def tv(v):
    return float(np.abs(np.diff(np.asarray(v))).sum())


def load_gridext(path):
    rows, funcs = [], {}
    for line in open(path):
        r = json.loads(line)
        if not r.get("ok"):
            continue
        truth = _truth_on_grid(r["func"], r["n"], r["seed"])
        base = dict(func=r["func"], n=r["n"], noise=r["noise"], seed=r["seed"])
        for arm, stages in r["arms"].items():
            prev_end = None
            for k, st in enumerate(stages):
                if st.get("diverged_at") is not None:
                    rows.append(dict(base, arm=arm, stage=k, grid=st["grid"], diverged=True))
                    break
                cur = pd.DataFrame(st["curve"])
                ibest = int(cur.val.idxmin())
                row = dict(base, arm=arm, stage=k, grid=st["grid"], np_ratio=st["np_ratio"], diverged=False,
                           test_start=cur.test.iloc[0], train_start=cur.train.iloc[0],
                           test_final=cur.test.iloc[-1], train_final=cur.train.iloc[-1],
                           test_min=cur.test.min(), test_es=cur.test.iloc[ibest], val_final=cur.val.iloc[-1],
                           val_es=cur.val.iloc[ibest], es_step=int(cur.step.iloc[ibest]),
                           tv_final=tv(st["final_func"]), tv_true=tv(truth),
                           func_rmse=float(np.sqrt(np.mean((np.asarray(st["final_func"]) - truth) ** 2))))
                if arm == "extend_es":
                    row["tv_es"] = tv(st["es_func"])
                if prev_end is not None and arm != "scratch":
                    row["test_prev"], row["train_prev"] = prev_end
                    row["jump_test"] = row["test_start"] / prev_end[0]
                    row["jump_train"] = row["train_start"] / prev_end[1]
                    rec = cur.index[(cur.test <= prev_end[0]) & (cur.step > 0)]
                    row["recover_step"] = int(cur.step[rec[0]]) if len(rec) else np.nan
                if arm == "extend_es":
                    h = cur[cur.step == st["handed_over_step"]].iloc[0]
                    prev_end = (h.test, h.train)
                else:
                    prev_end = (cur.test.iloc[-1], cur.train.iloc[-1])
                rows.append(row)
                funcs[(r["func"], r["n"], r["noise"], r["seed"], arm, st["grid"])] = (
                    st["final_func"], st.get("es_func"), cur)
            funcs[(r["func"], r["n"], r["noise"], r["seed"], "truth")] = truth
    return pd.DataFrame(rows), funcs


def report_gridext(path, out):
    g, funcs = load_gridext(path)
    g.to_csv(os.path.join(out, "gridext_stages.csv"), index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 40)
    txt = [f"Jobs: {g[['func','n','noise','seed']].drop_duplicates().shape[0]}; "
           f"diverged stages: {int(g.diverged.sum())}", ""]
    sw = g[g.jump_test.notna()]
    txt += ["--- jump at each refinement (test RMSE right after initialising the finer grid / before) ---",
            sw.groupby(["func", "noise", "arm"]).agg(
                switches=("jump_test", "size"), median_jump=("jump_test", "median"),
                q90_jump=("jump_test", lambda v: v.quantile(0.9)),
                frac_up_10pct=("jump_test", lambda v: (v > 1.1).mean()),
                median_train_jump=("jump_train", "median"),
                frac_recovered=("recover_step", lambda v: v.notna().mean()),
                median_recover_step=("recover_step", "median")).round(3).to_string(), ""]
    txt += ["--- jump by grid reached (extend arm, all functions) ---",
            sw[sw.arm == "extend"].pivot_table(index="grid", columns="noise", values="jump_test",
                                               aggfunc="median").round(3).to_string(), ""]
    for col in ["test_final", "test_es"]:
        txt += [f"--- median {col} by grid, arm, noise ---",
                g.pivot_table(index=["func", "noise", "grid"], columns="arm", values=col,
                              aggfunc="median").round(4).to_string(), ""]
    # relative to G = 3 (as in the original figure 4)
    base = g[g.stage == 0].set_index(["func", "n", "noise", "seed", "arm"]).test_final
    g["rel_g3"] = g.test_final.values / base.reindex(pd.MultiIndex.from_frame(
        g[["func", "n", "noise", "seed", "arm"]])).values
    txt += ["--- final test relative to G = 3 (median), extend arm ---",
            g[g.arm == "extend"].pivot_table(index=["func", "grid"], columns="noise", values="rel_g3",
                                             aggfunc="median").round(2).to_string(), ""]
    # which grid would a practitioner pick by validation error?
    pick = g.loc[g.groupby(["func", "n", "noise", "seed", "arm"]).val_final.idxmin()]
    txt += ["--- grid chosen by validation error (final checkpoint of each stage) ---",
            pick.groupby(["func", "noise", "arm"]).grid.agg(lambda v: dict(v.value_counts())).to_string(), ""]
    last = g.loc[g.groupby(["func", "n", "noise", "seed", "arm"]).stage.idxmax()]
    lw = last.pivot_table(index=["func", "n", "noise", "seed"], columns="arm", values="test_final")
    lw["ext_vs_scratch"] = lw.extend / lw.scratch
    lw["es_vs_ext"] = lw.extend_es / lw.extend
    txt += ["--- last grid: extend / scratch and extend_es / extend (median ratio, fraction < 1) ---",
            lw.groupby(["func", "noise"]).agg(
                ext_vs_scratch=("ext_vs_scratch", "median"), frac_ext_better=("ext_vs_scratch", lambda v: (v < 1).mean()),
                es_vs_ext=("es_vs_ext", "median"), frac_es_better=("es_vs_ext", lambda v: (v < 1).mean())
            ).round(2).to_string(), ""]
    allw = g.pivot_table(index=["func", "n", "noise", "seed", "grid"], columns="arm", values="test_final")
    allw["r"] = allw.extend / allw.scratch
    txt += ["--- every grid: extend / scratch (median), by function and noise ---",
            allw.reset_index().pivot_table(index=["func", "grid"], columns="noise", values="r",
                                           aggfunc="median").round(2).to_string(), ""]
    g["tv_ratio"] = g.tv_final / g.tv_true
    txt += ["--- total variation of the learned function / true function (median), extend arm ---",
            g[g.arm == "extend"].pivot_table(index=["func", "grid"], columns="noise", values="tv_ratio",
                                             aggfunc="median").round(2).to_string(), "",
            "--- same, against N/P bins (all arms, final checkpoints) ---",
            g.assign(npb=pd.cut(g.np_ratio, [0, 1, 2, 4, 8, 16, 64], right=False)).pivot_table(
                index="npb", columns="noise", values="tv_ratio", aggfunc="median", observed=True).round(2).to_string(), ""]
    txt = "\n".join(txt)
    open(os.path.join(out, "gridext_report.txt"), "w").write(txt + "\n")
    print(txt)
    return g, funcs


def fig_gridext(g, funcs, out, n=300, seed=0):
    """(a) loss curves through the refinement schedule; (b) learned functions."""
    import matplotlib.pyplot as plt
    import kan_sweep as S
    names = {"damped_sine": "damped sine", "j0_bessel": r"Bessel $J_0(20x)$"}
    # (a) curves
    fig, axes = plt.subplots(2, 3, figsize=(7, 4.2), sharex=True, sharey="row")
    for i, func in enumerate(["damped_sine", "j0_bessel"]):
        for j, noise in enumerate([0.0, 0.1, 0.4]):
            ax = axes[i, j]
            grids = sorted(g[(g.func == func) & (g.n == n)].grid.unique())
            off = 0
            for k, G in enumerate(grids):
                for arm, col, ls, lw, lab in [("extend", "#0072B2", "-", 1.2, "extension, test"),
                                              ("scratch", "#555555", ":", 1.2, "from scratch, test")]:
                    cur = funcs[(func, n, noise, seed, arm, G)][2]
                    ax.plot(off + cur.step, cur.test, color=col, ls=ls, lw=lw, label=lab if k == 0 else None)
                cur = funcs[(func, n, noise, seed, "extend", G)][2]
                ax.plot(off + cur.step, cur.train, color="#56B4E9", lw=0.7, alpha=0.8,
                        label="extension, training" if k == 0 else None)
                if k:
                    ax.axvline(off, color="#999999", lw=0.5)
                ax.text(off + 100, 1.0, f"G={G}", ha="center", va="top", fontsize=6.5,
                        transform=ax.get_xaxis_transform())
                off += cur.step.iloc[-1] + 1
            ax.set_yscale("log")
            if noise:
                ax.axhline(noise, color="#D55E00", lw=0.6, ls="--")
            if i == 0:
                ax.set_title(rf"$\sigma$ = {noise}", fontsize=9, pad=12)
            if j == 0:
                ax.set_ylabel(f"{names[func]}\nRMSE (std(y))")
            if i == 1:
                ax.set_xlabel("LBFGS step (cumulative)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(out, f"fig4a_gridext_curves.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    # (b) learned functions at sigma = 0.1
    noise = 0.1
    fig, axes = plt.subplots(2, 3, figsize=(7, 4.0), sharex=True, sharey="row")
    for i, func in enumerate(["damped_sine", "j0_bessel"]):
        d = S.make_data(func, n, noise, seed)
        truth = funcs[(func, n, noise, seed, "truth")]
        for j, G in enumerate([5, 20, 50]):
            ax = axes[i, j]
            ax.scatter(d["x"].numpy().ravel(), d["y"].numpy().ravel(), s=2, color="#BBBBBB", lw=0, zorder=0)
            ax.plot(FUNC_GRID, truth, color="k", lw=1.0, label="true function")
            ax.plot(FUNC_GRID, funcs[(func, n, noise, seed, "extend", G)][0], color="#0072B2", lw=1.1,
                    label="extension, final")
            ax.plot(FUNC_GRID, funcs[(func, n, noise, seed, "extend_es", G)][1], color="#009E73", lw=1.1,
                    ls="--", label="extension, early-stopped stages")
            ax.plot(FUNC_GRID, funcs[(func, n, noise, seed, "scratch", G)][0], color="#D55E00", lw=0.9,
                    ls=":", label="from scratch, final")
            npr = g[(g.n == n) & (g.grid == G)].np_ratio.iloc[0]
            if i == 0:
                ax.set_title(f"G = {G} (N/P = {npr:.1f})", fontsize=9)
            if j == 0:
                ax.set_ylabel(names[func])
            if i == 1:
                ax.set_xlabel("x")
            lo, hi = truth.min(), truth.max()
            ax.set_ylim(lo - 0.25 * (hi - lo), hi + 0.25 * (hi - lo))
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(out, f"fig4b_gridext_functions.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Stage 'optim' (Reviewer 1 comment 2, Reviewer 2 minor 1): both architectures under both
# optimisers on the same data and initialisations. The KAN-LBFGS and MLP-AdamW runs of the
# same configurations come from the transfer stage.
# ---------------------------------------------------------------------------
COMBO_STYLE = {"KAN-LBFGS": ("#0072B2", "o", "-"), "KAN-AdamW": ("#56B4E9", "^", "-"),
               "MLP-AdamW": ("#555555", "s", "--"), "MLP-LBFGS": ("#AAAAAA", "D", "--")}


def load_curves(path, keep=None):
    rows = []
    for line in open(path):
        r = json.loads(line)
        if not r.get("ok"):
            continue
        key = (r["func"], r["n"], r["grid"], r["seed"])
        if keep is not None and key not in keep:
            continue
        for combo, res in r["results"].items():
            for s, cur in (res.get("curves") or {}).items():
                for c in cur:
                    rows.append(dict(func=r["func"], n=r["n"], grid=r["grid"], seed=r["seed"],
                                     np_ratio=r["np_ratio"], combo=combo, noise=float(s), **c))
    return pd.DataFrame(rows)


def report_optim(path, transfer_path, out):
    opt = load(path)
    keep = set(map(tuple, opt[["func", "n", "grid", "seed"]].drop_duplicates().to_numpy()))
    tr = load(transfer_path)
    tr = tr[[k in keep for k in map(tuple, tr[["func", "n", "grid", "seed"]].to_numpy())]]
    df = pd.concat([tr, opt], ignore_index=True)
    df.to_csv(os.path.join(out, "optim_runs.csv"), index=False)
    c = cells(df)
    c.to_csv(os.path.join(out, "optim_cells.csv"), index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 40)
    ncell = c[["func", "n", "grid"]].drop_duplicates().shape[0]
    txt = [f"Configurations: {len(keep)} jobs; cells kept (KAN-LBFGS fits clean, test < 0.1): {ncell} of "
           f"{df[['func','n','grid']].drop_duplicates().shape[0]}; diverged trainings: "
           f"{int(df[df.variant=='final'].diverged.sum())}", ""]
    bins = (0, 0.5, 1, 2, 4, 8, 16, np.inf)
    for col in ["beta", "test", "clean", "absorb"]:
        cc = c if col != "clean" else c[c.noise == 0.1]
        txt += [f"--- median {col} by N/P bin ---",
                binned_table(cc, col, bins).to_string(), ""]
    for level in [0.1, 0.2]:
        txt += [f"--- thresholds: N/P where median beta falls to {level} ---",
                thresholds(c, level).round(2).to_string(index=False), ""]
    # cost: function evaluations and seconds per training
    cost = df.groupby(["combo", "variant"]).agg(
        evals_median=("evals", "median"), evals_q90=("evals", lambda v: v.quantile(0.9)),
        sec_median=("sec", "median"), sec_q90=("sec", lambda v: v.quantile(0.9)),
        step_median=("step", "median"))
    txt += ["--- cost per training: function evaluations (loss + gradient) and wall-clock seconds ---",
            cost.round(1).to_string(), "",
            "--- median seconds per training by N (final) ---",
            df[df.variant == "final"].pivot_table(index="n", columns="combo", values="sec",
                                                  aggfunc="median").round(1).to_string(), ""]
    # how fast is the noise fitted: evaluations and seconds until the training RMSE first falls
    # to 0.7 sigma (beta of about 0.5 under the projection relation) at sigma = 0.4
    cur = pd.concat([load_curves(transfer_path, keep), load_curves(path, keep)], ignore_index=True)
    cur = cur[cur.noise == 0.4]
    hit = []
    for k, d in cur.groupby(["func", "n", "grid", "seed", "combo"]):
        d = d.sort_values("evals")
        h = d[d.train <= 0.7 * 0.4]
        hit.append(dict(zip(["func", "n", "grid", "seed", "combo"], k), np_ratio=d.np_ratio.iloc[0],
                        reached=len(h) > 0, evals=h.evals.iloc[0] if len(h) else np.nan,
                        sec=h.sec.iloc[0] if len(h) else np.nan))
    hit = pd.DataFrame(hit)
    hit["npb"] = pd.cut(hit.np_ratio, [0, 1, 2, 4, np.inf], right=False)
    txt += ["--- sigma = 0.4: training RMSE reaches 0.7 sigma (noise being memorised) ---",
            hit.groupby(["npb", "combo"], observed=True).agg(
                frac_reached=("reached", "mean"), evals_median=("evals", "median"),
                sec_median=("sec", "median"), runs=("reached", "size")).round(2).to_string(), ""]
    txt = "\n".join(txt)
    open(os.path.join(out, "optim_report.txt"), "w").write(txt + "\n")
    print(txt)
    return c


def fig_optim(c, out):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.9), sharey=True)
    for ax, variant, title in zip(axes, ["final", "early"], ["(a) final checkpoint", "(b) early-stopped"]):
        for combo in ["KAN-LBFGS", "KAN-AdamW", "MLP-AdamW", "MLP-LBFGS"]:
            col, mk, ls = COMBO_STYLE[combo]
            d = c[(c.combo == combo) & (c.variant == variant)]
            g = T.binned(d.assign(value=d.beta))
            ax.plot(g.x, g.med, color=col, marker=mk, ls=ls, lw=1.5, ms=4, label=combo.replace("-", ", "))
        ax.axhline(0.1, color="k", lw=0.7, ls=":")
        ax.set_xscale("log")
        ax.set_xlabel("training points per parameter, N/P")
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_ylim(-0.05, 1.05)
    axes[0].set_ylabel(r"noise transfer $\beta$")
    axes[0].legend(frameon=False, fontsize=7.5, loc="upper right")
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(out, f"fig_optim_transfer.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Stage 'depth' (Reviewer 1, comment 7): KANs with 1, 2 and 3 hidden layers of width 5.
# ---------------------------------------------------------------------------
DEPTH_STYLE = {1: ("#0072B2", "o", "-"), 2: ("#009E73", "^", "-"), 3: ("#D55E00", "s", "-")}


def report_depth(path, out, transfer_path=None):
    df = load(path)
    df.to_csv(os.path.join(out, "depth_runs.csv"), index=False)
    c = cells(df)
    c.to_csv(os.path.join(out, "depth_cells.csv"), index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 40)
    allc = df[["func", "width", "n", "grid"]].drop_duplicates()
    keptc = c[["func", "width", "n", "grid"]].drop_duplicates()
    txt = [f"Jobs: {df[['func','width','n','grid','seed']].drop_duplicates().shape[0]}; diverged trainings: "
           f"{int(df[df.variant=='final'].diverged.sum())}",
           "cells kept (KAN fits clean, test < 0.1) by depth: "
           + ", ".join(f"{d}: {(keptc.width.str.count('-') - 1 == d).sum()} of {(allc.width.str.count('-') - 1 == d).sum()}"
                       for d in (1, 2, 3)), ""]
    bins = (0, 0.25, 0.5, 1, 2, 4, 8, 16, 64, np.inf)
    for col in ["beta", "test", "absorb"]:
        cc = c.assign(npb=pd.cut(c.np_ratio, bins, right=False))
        txt += [f"--- median {col} by N/P bin and depth ---",
                cc.pivot_table(index="npb", columns=["variant", "noise", "depth"], values=col,
                               aggfunc="median", observed=True).round(2).to_string(), ""]
    clean = c[(c.noise == 0.1) & (c.variant == "final")]
    txt += ["--- median clean test RMSE by N/P bin and depth ---",
            clean.assign(npb=pd.cut(clean.np_ratio, bins, right=False)).pivot_table(
                index="npb", columns="depth", values="clean", aggfunc="median", observed=True).round(3).to_string(), ""]
    for level in [0.1, 0.2]:
        rows = []
        for dep in (1, 2, 3):
            th = thresholds(c[c.depth == dep], level)
            th.insert(0, "depth", dep)
            rows.append(th)
        txt += [f"--- thresholds by depth: N/P where median beta falls to {level} ---",
                pd.concat(rows).round(2).to_string(index=False), ""]
    # same configurations at different depths: does depth change beta at matched N/P?
    # Compare each deeper cell with the depth-1 curve of the same function, interpolated in log N/P.
    ref = c[c.depth == 1]
    diffs = []
    for (f, v, nz), d in c[c.depth > 1].groupby(["func", "variant", "noise"]):
        r = ref[(ref.func == f) & (ref.variant == v) & (ref.noise == nz)].groupby("np_ratio").beta.median()
        if len(r) < 2:
            continue
        x, y = np.log(r.index.to_numpy()), r.to_numpy()
        for _, row in d.iterrows():
            lx = np.log(row.np_ratio)
            if x.min() <= lx <= x.max():
                diffs.append(dict(func=f, variant=v, noise=nz, depth=row.depth, np_ratio=row.np_ratio,
                                  diff=row.beta - np.interp(lx, x, y)))
    diffs = pd.DataFrame(diffs)
    diffs["npb"] = pd.cut(diffs.np_ratio, [0, 1, 2, 4, 8, np.inf], right=False)
    txt += ["--- beta of deeper KANs minus the depth-1 curve at the same N/P (median, same function) ---",
            diffs.pivot_table(index="npb", columns=["variant", "depth"], values="diff", aggfunc="median",
                              observed=True).round(3).to_string(), "",
            "--- same, by function (final, all N/P within the depth-1 range) ---",
            diffs[diffs.variant == "final"].pivot_table(index="func", columns="depth", values="diff",
                                                        aggfunc="median").round(3).to_string(), ""]
    txt = "\n".join(txt)
    open(os.path.join(out, "depth_report.txt"), "w").write(txt + "\n")
    print(txt)
    return c


def fig_depth(c, out):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.9), sharey=True)
    for ax, variant, title in zip(axes, ["final", "early"], ["(a) final checkpoint", "(b) early-stopped"]):
        for dep in (1, 2, 3):
            col, mk, ls = DEPTH_STYLE[dep]
            d = c[(c.depth == dep) & (c.variant == variant)]
            ax.scatter(d.np_ratio, d.beta, s=5, alpha=0.2, color=col, marker=mk, lw=0)
            # factor-of-two bins with at least 3 cells: the deeper networks have few cells per bin
            b = d.assign(b=pd.cut(d.np_ratio, 2.0 ** np.arange(-4, 7))).groupby("b", observed=True)
            g = pd.DataFrame({"x": b.np_ratio.apply(lambda v: float(np.exp(np.log(v).mean()))),
                              "med": b.beta.median(), "k": b.size()})
            g = g[g.k >= 3]
            ax.plot(g.x, g.med, color=col, marker=mk, ls=ls, lw=1.5, ms=4,
                    label=f"{dep} hidden layer" + ("s" if dep > 1 else ""))
        ax.axhline(0.1, color="k", lw=0.7, ls=":")
        ax.set_xscale("log")
        ax.set_xlabel("training points per parameter, N/P")
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_ylim(-0.05, 1.05)
    axes[0].set_ylabel(r"noise transfer $\beta$")
    axes[0].legend(frameon=False, fontsize=7.5, loc="upper right")
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(out, f"fig_depth_transfer.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["transfer", "gridext", "optim", "depth"])
    ap.add_argument("jsonl")
    ap.add_argument("--out", default="analysis_revision")
    ap.add_argument("--transfer", default="revision_transfer.jsonl",
                    help="transfer-stage results (needed by the optim stage)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.stage == "transfer":
        report_transfer(a.jsonl, a.out)
    elif a.stage == "gridext":
        g, funcs = report_gridext(a.jsonl, a.out)
        setup_mpl()
        fig_gridext(g, funcs, a.out)
    elif a.stage == "optim":
        c = report_optim(a.jsonl, a.transfer, a.out)
        setup_mpl()
        fig_optim(c, a.out)
    elif a.stage == "depth":
        c = report_depth(a.jsonl, a.out)
        setup_mpl()
        fig_depth(c, a.out)


if __name__ == "__main__":
    main()
