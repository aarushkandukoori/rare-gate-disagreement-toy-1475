"""Toy illustration on synthetic data: rare gate disagreements and recovery.

Inspired by Zhao et al., "Rare Gate Disagreements Can Limit Plasticity: When
Gradient Flow Mispredicts Finite-Batch SGD" (arXiv:2610.11475).

What it does (all numbers and choices below are this toy's own):
  1. Builds near-clone checkpoints: two ReLU units at a small angle delta0.
     A smaller delta0 stands in for longer pretraining with weight decay.
  2. Runs population gradient descent (Euler steps of gradient flow) on the
     target task from each checkpoint and records the recovery time.
  3. Runs online minibatch SGD from the same checkpoints for a fixed horizon
     over a grid of batch sizes b and angles delta0, many seeds per cell, and
     counts every sampled input on which the two gates disagree.
  4. Plots the SGD recovery fraction against the budget b*delta0/eta next to
     a simple Poisson guide (chance of at least one sampled disagreement if
     the angle only decays).

Run from the repo root:  python3 src/run_demo.py
Only the Python standard library is required. matplotlib draws the figure
when it is installed, otherwise a small built-in PNG writer is used.
"""
import json
import math
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from toy_model import clone_checkpoint, gf_run, sgd_run  # noqa: E402
from plotting import save_figure  # noqa: E402

ETA = 0.05             # step size for both GD and SGD (toy choice)
LAM = 0.05             # weight decay in the target phase (toy choice)
THRESH = 1.5           # a run counts as recovered once the angle exceeds 1.5 rad
BATCHES = [1, 2, 4, 8]
DELTAS = [10.0 ** (-4.5 + 0.5 * i) for i in range(7)]  # about 3e-5 up to 3e-2
SEEDS = 20             # SGD seeds per (b, delta0) cell
HORIZON_CAP = 3000     # upper limit on SGD steps
GF_TMAX = 400.0        # upper limit on gradient flow time
LOW, HIGH = 0.01, 1.0  # budget bins used in the summary
EX_DELTA, EX_B, EX_STREAMS = 1e-3, 2, 5  # example trajectories (left panel)


def poisson_guide(budget, horizon):
    """Chance of at least one sampled disagreement if the angle only decays.

    Expected wedge samples = sum_k b * delta_k / pi, with
    delta_k = delta0 * (1 - eta*lam)^k, written in terms of
    budget = b * delta0 / eta. This is a rough guide, not a fit.
    """
    q = 1.0 - ETA * LAM
    s = (1.0 - q ** horizon) / (ETA * LAM)
    m = budget * ETA * s / math.pi
    return 1.0 - math.exp(-m)


def mean(v):
    return sum(v) / len(v) if v else None


def rnd(v, k=3):
    return "none" if v is None else round(v, k)


def main():
    t0 = time.time()
    out_dir = os.path.join(os.path.dirname(HERE), "results")
    os.makedirs(out_dir, exist_ok=True)

    # 1. Population gradient descent from each checkpoint.
    gf_times = []
    for d in DELTAS:
        w1, w2 = clone_checkpoint(d, LAM)
        t_rec, _ = gf_run(w1, w2, ETA, LAM, GF_TMAX, THRESH)
        gf_times.append(t_rec)
    done = [t for t in gf_times if t is not None]
    if done and len(done) == len(gf_times):
        horizon = min(HORIZON_CAP, int(math.ceil(1.5 * max(done) / ETA)))
    else:
        horizon = HORIZON_CAP

    # 2. Online SGD sweep over batch size and starting angle.
    frac = {}
    failed_dis, recovered_dis = [], []
    for ib, b in enumerate(BATCHES):
        for idd, d in enumerate(DELTAS):
            w1, w2 = clone_checkpoint(d, LAM)
            hits = 0
            for s in range(SEEDS):
                rng = random.Random(100003 * (ib + 1) + 1009 * (idd + 1) + s)
                run = sgd_run(w1, w2, b, ETA, LAM, horizon, THRESH, rng)
                if run["recovered"]:
                    hits += 1
                    recovered_dis.append(run["disagreements"])
                else:
                    failed_dis.append(run["disagreements"])
            frac[(b, d)] = hits / SEEDS

    # 3. Summaries in terms of the disagreement budget b*delta0/eta.
    budgets = {k: k[0] * k[1] / ETA for k in frac}
    low = [frac[k] for k in frac if budgets[k] < LOW]
    high = [frac[k] for k in frac if budgets[k] > HIGH]
    gap = mean([abs(frac[k] - poisson_guide(budgets[k], horizon)) for k in frac])
    zero_fail = mean([1.0 if n == 0 else 0.0 for n in failed_dis])
    min_rec = min(recovered_dis) if recovered_dis else None

    # 4. Example trajectories from one checkpoint, run for the full horizon.
    w1, w2 = clone_checkpoint(EX_DELTA, LAM)
    every = max(1, horizon // 150)
    _, gf_traj = gf_run(w1, w2, ETA, LAM, horizon * ETA, THRESH,
                        stop_on_recover=False, record_every=every)
    ex_runs = []
    for s in range(EX_STREAMS):
        ex_runs.append(sgd_run(w1, w2, EX_B, ETA, LAM, horizon, THRESH,
                               random.Random(777 + s), stop_on_recover=False,
                               record_every=every))
    ex_rec = sum(1 for r in ex_runs if r["recovered"])

    # 5. Figure.
    series_a = [{"x": [p[0] for p in gf_traj], "y": [p[1] for p in gf_traj],
                 "kind": "line", "gray": 0.0, "lw": 1.8,
                 "label": "population GD"}]
    for i, r in enumerate(ex_runs):
        series_a.append({"x": [p[0] for p in r["traj"]],
                         "y": [p[1] for p in r["traj"]],
                         "kind": "line", "gray": 0.5, "dash": True, "lw": 1.0,
                         "label": "online SGD (%d seeds)" % EX_STREAMS if i == 0 else None})
    left = {"title": "Angle from one checkpoint (delta0=%.0e, b=%d)" % (EX_DELTA, EX_B),
            "xlabel": "target time (steps x eta)", "ylabel": "angle between units (rad)",
            "ylog": True, "series": series_a, "hlines": [THRESH],
            "legend_loc": "upper left"}
    markers, grays = ["o", "s", "^", "D"], [0.0, 0.3, 0.5, 0.65]
    series_b = []
    for i, b in enumerate(BATCHES):
        series_b.append({"x": [b * d / ETA for d in DELTAS],
                         "y": [frac[(b, d)] for d in DELTAS],
                         "kind": "both", "marker": markers[i], "gray": grays[i],
                         "lw": 0.8, "label": "b=%d" % b})
    xmin, xmax = min(budgets.values()), max(budgets.values())
    gx = [xmin * (xmax / xmin) ** (i / 59.0) for i in range(60)]
    series_b.append({"x": gx, "y": [poisson_guide(x, horizon) for x in gx],
                     "kind": "line", "dash": True, "gray": 0.0, "lw": 1.2,
                     "label": "Poisson guide"})
    right = {"title": "SGD recovery within %d steps (%d seeds)" % (horizon, SEEDS),
             "xlabel": "disagreement budget b*delta0/eta",
             "ylabel": "fraction of seeds recovered", "xlog": True,
             "ylim": (-0.03, 1.03), "series": series_b, "legend_loc": "upper left"}
    spec = {"title": "Synthetic data toy: recovery needs a sampled gate disagreement",
            "panels": [left, right]}
    renderer = save_figure(spec, os.path.join(out_dir, "figure.png"))

    results = {
        "eta": ETA,
        "lam": LAM,
        "horizon_steps": horizon,
        "seeds_per_cell": SEEDS,
        "gf_cells_recovered": len(done),
        "gf_time_smallest_delta": rnd(gf_times[0], 2),
        "sgd_frac_budget_lt_0.01": rnd(mean(low)),
        "sgd_frac_budget_gt_1": rnd(mean(high)),
        "failed_zero_disagree_frac": rnd(zero_fail),
        "recovered_min_disagreements": "none" if min_rec is None else min_rec,
        "guide_mean_abs_gap": rnd(gap),
        "runtime_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(out_dir, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2)

    # 6. Plain-text summary.
    print("Toy two-unit ReLU regression on synthetic data (fixed seeds).")
    print("eta=%g lam=%g horizon=%d steps (%.1f time units), %d seeds per cell"
          % (ETA, LAM, horizon, horizon * ETA, SEEDS))
    print("Population GD recovery time per delta0:")
    for d, t in zip(DELTAS, gf_times):
        print("  delta0=%.1e  t=%s" % (d, "none" if t is None else "%.1f" % t))
    print("SGD recovery fraction (rows: b, columns: delta0):")
    print("       " + " ".join("%8.1e" % d for d in DELTAS))
    for b in BATCHES:
        print("  b=%-3d" % b + " ".join("%8.2f" % frac[(b, d)] for d in DELTAS))
    print("Mean recovery, budget < %g: %s   budget > %g: %s"
          % (LOW, results["sgd_frac_budget_lt_0.01"], HIGH, results["sgd_frac_budget_gt_1"]))
    print("Failed SGD runs with zero sampled disagreements: %s" % results["failed_zero_disagree_frac"])
    print("Fewest disagreements in any recovered run: %s" % results["recovered_min_disagreements"])
    print("Mean gap to the Poisson guide: %s" % results["guide_mean_abs_gap"])
    print("Example checkpoint: %d of %d SGD seeds recovered" % (ex_rec, EX_STREAMS))
    print("Figure renderer: %s" % renderer)
    print("Wrote results/results.json and results/figure.png in %.1f s" % results["runtime_s"])


if __name__ == "__main__":
    main()
