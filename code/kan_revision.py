"""
kan_revision.py — experiments requested in the MLST-106266 review (major revision).

Stages (each resumes where it stopped, like the other scripts)
    smoke     one small job of every stage, to check the installation (~10 min)
    transfer  paired noise-transfer runs (Reviewer 2, major 1 and 2): for every
              cell the KAN (LBFGS) and the MLP (AdamW) are trained on the SAME data
              from the SAME initialisation with clean labels and with noise
              sigma = 0.1 and 0.4. The noise-transfer coefficient
                  beta = <f_sigma - f_0, eps> / <eps, eps>
              on the training points says how much of the injected noise the
              trained model reproduces (0 = ignored, 1 = copied).
    optim     the same paired runs with the optimisers swapped (Reviewer 1.2,
              Reviewer 2 minor 1): KAN trained with AdamW (8000 steps, the MLP
              recipe) and MLP trained with LBFGS (200 steps, the KAN recipe).
              Function/gradient evaluations and wall time are logged.
    gridext   grid extension looked at step by step (Reviewer 1.3 and 1.4):
              loss after every LBFGS step including right after each refinement,
              the learned 1-D function after every stage, for extension,
              extension with per-stage early stopping, and training from scratch.
    depth     KANs with one, two and three hidden layers (Reviewer 1.7), paired
              as in 'transfer'.

Usage (same folder as kan_sweep.py and kan_followup.py; outside OneDrive/Drive)
    python kan_revision.py --stage smoke --workers 4
    python kan_revision.py --stage transfer --workers 10
    python kan_revision.py --stage optim --workers 10
    python kan_revision.py --stage gridext --workers 10
    python kan_revision.py --stage depth --workers 10

Results go to revision_<stage>.jsonl. Stop any time by closing the window; run
the same command again to continue.
"""

import argparse
import copy
import json
import math
import os
import random
import sys
import tempfile
import time
from multiprocessing import Pool

import numpy as np
import torch

import kan_sweep as S
import kan_followup as F   # registers nothing new that we need, but gives quiet() and _pykan()

SIGMAS = [0.0, 0.1, 0.4]
MAX_NG = 50000
ADAM_STEPS, ADAM_EVERY = 8000, 100
LBFGS_STEPS = 200
SUBSET = ["damped_sine", "exp_sin_sq", "radial", "feyn_I_6_2"]
FUNC_GRID = torch.linspace(-1, 1, 401)[:, None]   # where 1-D learned functions are stored


# ---------------------------------------------------------------------------
# Training with predictions at the final and the early-stopped checkpoint
# ---------------------------------------------------------------------------
def _eval(model, d):
    with torch.no_grad():
        p_tr, p_va, p_te = model(d["x"]), model(d["x_val"]), model(d["x_te"])
    r = lambda p, y: torch.sqrt(torch.mean((p - y) ** 2)).item()
    return p_tr, p_te, dict(train=r(p_tr, d["y"]), val=r(p_va, d["y_val"]), test=r(p_te, d["y_te"]))


class Tracker:
    """Keeps the curve and the predictions at the best validation checkpoint."""

    def __init__(self):
        self.curve, self.best_val, self.best = [], math.inf, None

    def add(self, model, d, step, evals, seconds):
        p_tr, p_te, m = _eval(model, d)
        if not all(math.isfinite(v) for v in m.values()):
            return False
        self.curve.append(dict(step=step, evals=evals, sec=round(seconds, 3), **m))
        if m["val"] < self.best_val:
            self.best_val = m["val"]
            self.best = dict(step=step, evals=evals, sec=round(seconds, 3), p_tr=p_tr.clone(), p_te=p_te.clone(), **m)
        self.final = dict(step=step, evals=evals, sec=round(seconds, 3), p_tr=p_tr, p_te=p_te, **m)
        return True


def _lbfgs(params):
    from kan.LBFGS import LBFGS
    return LBFGS(params, lr=1, history_size=10, line_search_fn="strong_wolfe",
                 tolerance_grad=1e-32, tolerance_change=1e-32, tolerance_ys=1e-32)


def build(model_kind, width, grid, n_in, seed):
    if model_kind == "KAN":
        m = F._pykan(width, grid, seed)
        p = sum(q.numel() for n, q in m.named_parameters() if q.requires_grad and n.startswith("act_fun."))
        return m, p, m.get_params()
    p_kan = S.kan_param_count(width, grid)
    torch.manual_seed(seed)
    m = S.MLP(n_in, S.mlp_hidden_for(n_in, p_kan))
    return m, sum(q.numel() for q in m.parameters()), list(m.parameters())


def train(model_kind, opt_kind, d, width, grid, n_in, seed, every=None):
    """One training run. Returns the tracker (curve, final and best checkpoints)."""
    model, n_params, params = build(model_kind, width, grid, n_in, seed)
    x, y = d["x"], d["y"]
    tr = Tracker()
    counter = {"evals": 0}
    t_train = 0.0
    grid_updates = model_kind == "KAN"

    def loss_fn():
        counter["evals"] += 1
        return torch.mean((model(x) - y) ** 2)

    if opt_kind == "LBFGS":
        # every step for the first 50 (where the best early-stopping point lies), then every 5
        opt, steps, every = _lbfgs(params), LBFGS_STEPS, every or 5

        def closure():
            opt.zero_grad()
            loss = loss_fn()
            loss.backward()
            return loss
    else:
        opt = torch.optim.AdamW(params, lr=3e-3, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ADAM_STEPS)
        steps, every = ADAM_STEPS, every or ADAM_EVERY

    diverged = None
    tr.add(model, d, 0, 0, 0.0)
    for step in range(1, steps + 1):
        t0 = time.perf_counter()
        try:
            if grid_updates and (step - 1) % S.GRID_UPDATE_EVERY == 0 and (step - 1) < S.GRID_UPDATE_UNTIL:
                with torch.no_grad():
                    model.update_grid(x)
            if opt_kind == "LBFGS":
                opt.step(closure)
            else:
                opt.zero_grad()
                loss = loss_fn()
                loss.backward()
                opt.step()
                sched.step()
        except S.KANDiverged:
            diverged = step
            break
        t_train += time.perf_counter() - t0
        if step % every == 0 or step == steps or (opt_kind == "LBFGS" and step <= 50):
            if not tr.add(model, d, step, counter["evals"], t_train):
                diverged = step
                break
    tr.n_params, tr.diverged = n_params, diverged
    return tr


# ---------------------------------------------------------------------------
# Paired noise-transfer metrics
# ---------------------------------------------------------------------------
def paired_metrics(clean, noisy, eps, y_clean_tr, sigma):
    """Compare a noisy-label run with the clean-label run of the same data and init."""
    out = {}
    for variant, a, b in [("final", clean.final, noisy.final), ("early", clean.best, noisy.best)]:
        delta = (b["p_tr"] - a["p_tr"]).flatten()
        e = eps.flatten()
        beta = float(torch.dot(delta, e) / torch.dot(e, e))
        rho = float(np.corrcoef(delta.numpy(), e.numpy())[0, 1]) if delta.std() > 0 else 0.0
        resid_noisy = (b["p_tr"] - (y_clean_tr + eps)).flatten()     # training residual on noisy labels
        out[variant] = dict(
            beta=round(beta, 5), rho=round(rho, 5),
            delta_test_rmse=round(float(torch.sqrt(torch.mean((b["p_te"] - a["p_te"]) ** 2))), 6),
            test=round(b["test"], 6), train=round(b["train"], 6), val=round(b["val"], 6),
            clean_test=round(a["test"], 6),
            absorb=round(float(torch.sqrt(torch.mean(resid_noisy ** 2))) / sigma, 5),
            signal_err_train=round(float(torch.sqrt(torch.mean((b["p_tr"].flatten() - y_clean_tr.flatten()) ** 2))), 6),
            step=b["step"], evals=b["evals"], sec=b["sec"])
    return out


def paired_job(job, combos):
    """Train each (model, optimiser) at every sigma on identical data and initialisation."""
    func, n, grid, seed, width = job["func"], job["n"], job["grid"], job["seed"], job["width"]
    n_in = S.FUNCTIONS[func][0]
    data = {s: S.make_data(func, n, s, seed) for s in SIGMAS}
    y_clean = data[0.0]["y"]
    res = {}
    for model_kind, opt_kind in combos:
        runs = {}
        for s in SIGMAS:
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            runs[s] = train(model_kind, opt_kind, data[s], width, grid, n_in, seed)
        key = f"{model_kind}-{opt_kind}"
        entry = dict(n_params=runs[0.0].n_params,
                     diverged={str(s): runs[s].diverged for s in SIGMAS},
                     clean_final_test=round(runs[0.0].final["test"], 6),
                     # thinned curves: every checkpoint for Adam (every 100 steps), first 50 + every 10th for LBFGS
                     curves={str(s): [c for c in runs[s].curve
                                      if opt_kind == "AdamW" or c["step"] <= 50 or c["step"] % 10 == 0]
                             for s in SIGMAS})
        if all(runs[s].diverged is None for s in SIGMAS):
            for s in SIGMAS[1:]:
                eps = data[s]["y"] - y_clean          # exactly the injected noise (same generator draw)
                entry[f"sigma{s}"] = paired_metrics(runs[0.0], runs[s], eps, y_clean, s)
        res[key] = entry
    return dict(results=res)


# ---------------------------------------------------------------------------
# Grid extension, step by step
# ---------------------------------------------------------------------------
def _func_on_grid(model):
    with torch.no_grad():
        return [round(float(v), 5) for v in model(FUNC_GRID).flatten()]


def _train_stage(model, d, steps):
    """LBFGS with pykan's grid-update schedule; checkpoint after every step, plus step 0."""
    opt = _lbfgs(model.get_params())
    x, y = d["x"], d["y"]
    counter = {"evals": 0}

    def closure():
        counter["evals"] += 1
        opt.zero_grad()
        loss = torch.mean((model(x) - y) ** 2)
        loss.backward()
        return loss

    tr = Tracker()
    tr.add(model, d, 0, 0, 0.0)
    best_state = copy.deepcopy(model.state_dict())
    for step in range(1, steps + 1):
        try:
            if (step - 1) % S.GRID_UPDATE_EVERY == 0 and (step - 1) < S.GRID_UPDATE_UNTIL:
                with torch.no_grad():
                    model.update_grid(x)
            opt.step(closure)
        except S.KANDiverged:
            return tr, best_state, step
        prev_best = tr.best_val
        if not tr.add(model, d, step, counter["evals"], 0.0):
            return tr, best_state, step
        if tr.best_val < prev_best:
            best_state = copy.deepcopy(model.state_dict())
    return tr, best_state, None


def job_gridext(job, d):
    width, seed, n = job["width"], job["seed"], job["n"]
    grids = [g for g in [3, 5, 10, 20, 50, 100] if n * g <= MAX_NG]
    arms = {}
    with tempfile.TemporaryDirectory() as tmp:
        for arm in ["extend", "extend_es", "scratch"]:
            stages, prev = [], None
            for g in grids:
                model = F._pykan(width, g, seed, ckpt_path=tmp)
                if arm != "scratch" and prev is not None:
                    prev.save_act = True
                    with torch.no_grad(), F.quiet():
                        try:
                            model.initialize_from_another_model(prev, d["x"])
                        except S.KANDiverged:
                            stages.append(dict(grid=g, diverged_at=0))
                            break
                tr, best_state, div = _train_stage(model, d, LBFGS_STEPS)
                st = dict(grid=g, np_ratio=n / S.kan_param_count(width, g), diverged_at=div,
                          curve=[{k: (round(v, 6) if isinstance(v, float) else v) for k, v in c.items() if k != "sec"}
                                 for c in tr.curve],
                          final_func=_func_on_grid(model) if div is None else None)
                if arm == "extend_es" and div is None:
                    model.load_state_dict(best_state)          # hand over the early-stopped model
                    st["handed_over_step"] = tr.best["step"]
                    st["es_func"] = _func_on_grid(model)
                stages.append(st)
                if div is not None:
                    break
                prev = model
            arms[arm] = stages
    return dict(arms=arms)


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------
def make_jobs(stage):
    jobs = []
    if stage == "smoke":
        jobs = [dict(kind="transfer", func="exp_sin_sq", n=100, grid=5, seed=0),
                dict(kind="optim", func="damped_sine", n=100, grid=3, seed=0),
                dict(kind="gridext", func="damped_sine", n=300, noise=0.1, seed=0),
                dict(kind="depth", func="radial", n=100, grid=3, seed=0, depth=2)]
    elif stage == "transfer":
        for f in S.FUNCTIONS:
            if f in ("norm3", "additive3"):
                continue
            for n in [100, 300, 1000, 3000]:
                for g in [3, 5, 10, 20, 50]:
                    if n * g <= MAX_NG:
                        for s in range(3):
                            jobs.append(dict(kind="transfer", func=f, n=n, grid=g, seed=s))
    elif stage == "optim":
        for f in SUBSET:
            for n in [100, 300, 1000, 3000]:
                for g in [3, 10, 50]:
                    if n * g <= MAX_NG:
                        for s in range(3):
                            jobs.append(dict(kind="optim", func=f, n=n, grid=g, seed=s))
    elif stage == "gridext":
        for f in ["damped_sine", "j0_bessel"]:
            for n in [300, 1000]:
                for nz in [0.0, 0.1, 0.4]:
                    for s in range(3):
                        jobs.append(dict(kind="gridext", func=f, n=n, noise=nz, seed=s))
    elif stage == "depth":
        for f in SUBSET:
            for depth in [1, 2, 3]:
                for n in [100, 300, 1000, 3000]:
                    for g in [3, 10, 50]:
                        if n * g <= MAX_NG:
                            for s in range(3):
                                jobs.append(dict(kind="depth", func=f, n=n, grid=g, seed=s, depth=depth))
    else:
        raise ValueError(stage)
    for j in jobs:
        nv = S.FUNCTIONS[j["func"]][0]
        if j["kind"] == "depth":
            j["width"] = [nv] + [5] * j["depth"] + [1]
        elif j["kind"] == "gridext":
            j["width"] = [1, 3, 1]
        else:
            j["width"] = list(S.FUNCTIONS[j["func"]][2])
        g = j.get("grid", "ext")
        j["id"] = (f"{j['kind']}|{j['func']}|w{'-'.join(map(str, j['width']))}|N{j['n']}|G{g}"
                   f"|s{j.get('noise', 'paired')}|seed{j['seed']}")
        if "grid" in j:
            j["np_ratio"] = j["n"] / S.kan_param_count(j["width"], j["grid"])
    return jobs


COMBOS = {"transfer": [("KAN", "LBFGS"), ("MLP", "AdamW")],
          "optim": [("KAN", "AdamW"), ("MLP", "LBFGS")],
          "depth": [("KAN", "LBFGS")]}


def run_job(job):
    torch.set_num_threads(1)
    random.seed(job["seed"]); np.random.seed(job["seed"]); torch.manual_seed(job["seed"])
    t0 = time.time()
    try:
        before = dict(S.LSTSQ_FALLBACKS)
        if job["kind"] == "gridext":
            d = S.make_data(job["func"], job["n"], job["noise"], job["seed"])
            res = job_gridext(job, d)
        else:
            res = paired_job(job, COMBOS[job["kind"]])
        fb = {k: S.LSTSQ_FALLBACKS[k] - before[k] for k in before}
        return dict(job, ok=True, seconds=round(time.time() - t0, 1), lstsq_fallbacks=fb, **res)
    except Exception as e:
        return dict(job, ok=False, error=repr(e)[:500])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["smoke", "transfer", "optim", "gridext", "depth"])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="run only the N cheapest jobs (testing)")
    args = ap.parse_args()

    out = args.out or f"revision_{args.stage}.jsonl"
    jobs = make_jobs(args.stage)
    done = set()
    if os.path.exists(out):
        with open(out) as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                    if r.get("ok"):
                        done.add(r["id"])
                except json.JSONDecodeError:
                    pass
    todo = [j for j in jobs if j["id"] not in done]
    cost = lambda j: j["n"] * j.get("grid", 60) * (len(j["width"]) - 1)
    todo.sort(key=lambda j: -cost(j))
    if args.limit:
        todo = todo[-args.limit:]
    print(f"Stage '{args.stage}': {len(jobs)} jobs, {len(done)} already done, "
          f"{len(todo)} to run on {args.workers} workers. Results -> {out}", flush=True)
    if args.dry_run or not todo:
        return

    t0, finished, failed = time.time(), 0, 0
    with Pool(args.workers) as pool, open(out, "a") as fh:
        for r in pool.imap_unordered(run_job, todo):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            finished += 1
            if not r["ok"]:
                failed += 1
                print(f"  FAILED {r['id']}: {r['error']}", flush=True)
            if finished % 10 == 0 or finished == len(todo) or args.stage == "smoke":
                el = time.time() - t0
                print(f"[{finished}/{len(todo)}] {el / 3600:.2f} h elapsed, "
                      f"~{el / finished * (len(todo) - finished) / 3600:.1f} h left"
                      + (f", {failed} failed" if failed else ""), flush=True)
    print("Done." + (f" {failed} jobs failed; run the same command again to retry them." if failed else ""))


if __name__ == "__main__":
    sys.exit(main())
