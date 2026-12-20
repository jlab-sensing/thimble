#!/usr/bin/env python

"""LEACS on the random N-task chains of run_chain_sweep.py, and what its
compile-time search costs as N grows.

For every (n, epsilon) cell of run_chain_sweep.py, LEACS does what
run_leacs_baseline.py does for MATR: simulate every static plan
(static_plans: at most CAP_LIMIT capacitors, every task fits a full charge)
on TRAIN_NODE with each TRAIN_SEEDS sink seed for TRAIN_DURATION, keep the
plan with the highest mean throughput (then fewer capacitors, then less
leakage), and run it on the test nodes for the sweep's DURATION with the
sweep's SINK_SEED, so it walks the same chain as the Thimble runs. Chain,
catalog, nodes, source and seeds come from run_chain_sweep.py, and the LEACS
config, plan enumeration and training protocol from run_leacs_baseline.py,
so neither can drift.

The plan count grows as about 2**n (two capacitors: each task on either), so
only the cells with n in RANK_N are ranked. Every cell's plan count, its
ranking runs and their wall time (ranking runs x the measured mean seconds
per ranking run on WORKERS workers) go to cost.csv: the search LEACS needs
at that size.

Outputs, in data/chains/leacs/:
  ranking.jsonl         one record per finished ranking run (resume log)
  ranking/n<n>_eps<epsilon>.csv   a ranked cell's plans, best first
  cost.csv              per cell: plans, ranking runs, wall hours
  <hash>.pkl            the test runs (pickle_read.py 'chains/**/*.pkl')
Resumable: ranking runs in ranking.jsonl and saved test runs are skipped.

One queue of os.cpu_count() workers runs the ranking, then another the test
runs (slow nodes first), as run_chain_sweep.py does.
"""

import csv
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from PySpice.Spice.NgSpice.Shared import NgSpiceCommandError

from run_chain_sweep import (
    CATALOG,
    CHAIN_SEED,
    DURATION,
    EPSILONS,
    N_TASKS,
    NODES,
    SINK_SEED,
    SLOW_NODES,
    SOURCE,
)
from run_chain_sweep import OUT as CHAINS_OUT
from run_leacs_baseline import (
    CAP_LIMIT,
    CHARGE_EVERY_TASK,
    RUNTIME,
    TRAIN_DURATION,
    TRAIN_NODE,
    TRAIN_SEEDS,
    LeacsPlanConfig,
    static_plans,
)
from sim.chains import random_chain, random_sink
from sim.models import BonitoSource, CVCapacitor, SimulationRunner, SMSink

# n whose cells are ranked: 4 has 50 plans (100 ranking runs per cell), 8 has
# 790 (1580), 16 has 176630 (353260); see cost.csv
RANK_N = (4,)
WORKERS = os.cpu_count() or 4

OUT = os.path.join(CHAINS_OUT, "leacs", "")
PROGRESS = os.path.join(OUT, "ranking.jsonl")


def make_config(n, epsilon, plan, node, sink_seed, duration):
    return LeacsPlanConfig(
        plan=plan,
        charge_every_task=CHARGE_EVERY_TASK,
        src=BonitoSource(name=node, duration=duration, **SOURCE),
        caps=[CVCapacitor(C) for C in CATALOG],
        sink=SMSink(random_sink(n, epsilon, seed=CHAIN_SEED, sink_seed=sink_seed)),
        p_lines=2,
        name=f"leacs_n{n}_eps{epsilon:g}_{plan}/{node}/seed{sink_seed}",
        cap_limit=CAP_LIMIT,
        **RUNTIME,
    )


def plans_for(n):
    """static_plans for the n-task chain (tasks do not depend on epsilon)."""
    tasks, _ = random_chain(n, 0.0, seed=CHAIN_SEED)
    return static_plans(CATALOG, CAP_LIMIT, tasks)


def rank_one(job):
    """One ranking run, not saved: (job, tasks/h or None if ngspice failed,
    wall seconds)."""
    n, epsilon, plan, seed = job
    start = time.time()
    cfg = make_config(n, epsilon, plan, TRAIN_NODE, seed, TRAIN_DURATION)
    try:
        res = SimulationRunner([cfg], nproc=1).run(progress_bar=False)[0]
    except NgSpiceCommandError as e:
        print(f"  {cfg.name}: {e}", flush=True)
        return job, None, time.time() - start
    return job, res.config.depth * 3600 / TRAIN_DURATION, time.time() - start


def test_one(job):
    """One saved test run: (name, status), as run_chain_sweep.run_one."""
    cfg = make_config(*job, SINK_SEED, DURATION)
    if os.path.exists(os.path.join(OUT, f"{cfg.startup_hash}.pkl")):
        return cfg.name, "cached"
    runner = SimulationRunner([cfg], nproc=1, results_dir=OUT)
    try:
        res = runner.run(progress_bar=False)[0]
    except NgSpiceCommandError as e:
        print(f"  {cfg.name}: {e}", flush=True)
        return cfg.name, "failed"
    runner.save()
    return cfg.name, f"{res.config.depth} transitions"


def load_progress():
    """(n, epsilon, plan, seed) -> tasks/h (None: failed), and the wall
    seconds of each logged run."""
    scores, walls = {}, []
    if os.path.exists(PROGRESS):
        with open(PROGRESS) as fh:
            for line in fh:
                r = json.loads(line)
                scores[(r["n"], r["epsilon"], r["plan"], r["seed"])] = r["tph"]
                walls.append(r["wall_s"])
    return scores, walls


def rank(cells, plans):
    """Run every ranking job not yet in ranking.jsonl, appending each as it
    finishes. Returns the effective seconds per ranking run with WORKERS
    workers (phase wall time / runs), or None if nothing ran."""
    scores, _ = load_progress()
    jobs = [
        (n, eps, p, seed)
        for n, eps in cells
        for p, _, _ in plans[n]
        for seed in TRAIN_SEEDS
        if (n, eps, p, seed) not in scores
    ]
    print(f"ranking: {len(jobs)} runs to go on {TRAIN_NODE}", flush=True)
    if not jobs:
        return None
    start = time.time()
    with (
        ThreadPoolExecutor(WORKERS) as ex,
        open(PROGRESS, "a") as log,
    ):
        futures = [ex.submit(rank_one, job) for job in jobs]
        for done, fut in enumerate(as_completed(futures), 1):
            (n, eps, p, seed), tph, wall = fut.result()
            log.write(
                json.dumps(
                    dict(n=n, epsilon=eps, plan=p, seed=seed, tph=tph, wall_s=wall)
                )
                + "\n"
            )
            log.flush()
            if done % WORKERS == 0 or done == len(jobs):
                print(
                    f"  {done}/{len(jobs)} ranking runs ({time.time() - start:.0f} s)",
                    flush=True,
                )
    return (time.time() - start) / len(jobs)


def winner(n, eps, plans):
    """Write the cell's ranking CSV; return its best plan."""
    scores, _ = load_progress()
    per_plan = {p: [scores[(n, eps, p, s)] for s in TRAIN_SEEDS] for p, _, _ in plans}
    failed = {p for p, v in per_plan.items() if None in v}
    ranked = sorted(
        (r for r in plans if r[0] not in failed),
        key=lambda r: (-np.mean(per_plan[r[0]]), r[1], r[2]),
    )
    os.makedirs(os.path.join(OUT, "ranking"), exist_ok=True)
    path = os.path.join(OUT, "ranking", f"n{n}_eps{eps:g}.csv")
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            ["plan", "n_caps", "leak_W", "tasks_per_h"]
            + [f"seed{s}" for s in TRAIN_SEEDS]
        )
        for p, k, leak in ranked:
            w.writerow(
                [p, k, f"{leak:.3e}", f"{np.mean(per_plan[p]):.1f}"]
                + [f"{v:.1f}" for v in per_plan[p]]
            )
        for p, k, leak in (r for r in plans if r[0] in failed):
            w.writerow(
                [p, k, f"{leak:.3e}", "failed"]
                + ["failed" if v is None else f"{v:.1f}" for v in per_plan[p]]
            )
    best = ranked[0][0]
    print(
        f"  n={n} eps={eps:g}: {best} ({np.mean(per_plan[best]):.1f} tasks/h), "
        f"{len(failed)} failed",
        flush=True,
    )
    return best


def write_cost(plans, s_per_run):
    """cost.csv: per cell, plans, ranking runs, whether this sweep ranked it,
    and the ranking's wall hours on WORKERS workers at s_per_run (the
    measured mean) seconds per ranking run."""
    path = os.path.join(OUT, "cost.csv")
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            ["n", "epsilon", "plans", "ranking_runs", "ranked", "workers", "wall_h"]
        )
        for n in N_TASKS:
            for eps in EPSILONS:
                runs = len(plans[n]) * len(TRAIN_SEEDS)
                hours = "" if s_per_run is None else f"{runs * s_per_run / 3600:.1f}"
                w.writerow([n, eps, len(plans[n]), runs, n in RANK_N, WORKERS, hours])
    print(f"wrote {path}", flush=True)


def main():
    start = time.time()
    os.makedirs(OUT, exist_ok=True)
    plans = {n: plans_for(n) for n in N_TASKS}
    for n in N_TASKS:
        print(f"n={n}: {len(plans[n])} plans", flush=True)
    cells = [(n, eps) for n in RANK_N for eps in EPSILONS]

    s_per_run = rank(cells, plans)
    if s_per_run is None:  # resumed with ranking done: use the logged runs
        _, walls = load_progress()
        s_per_run = sum(walls) / len(walls) / WORKERS if walls else None
    write_cost(plans, s_per_run)

    best = {cell: winner(*cell, plans[cell[0]]) for cell in cells}
    jobs = [(n, eps, best[(n, eps)], node) for n, eps in cells for node in NODES]
    jobs.sort(key=lambda job: job[3] not in SLOW_NODES)  # stable: slow nodes first
    print(f"test: {len(jobs)} runs", flush=True)
    failed = []
    with ThreadPoolExecutor(WORKERS) as ex:
        futures = [ex.submit(test_one, job) for job in jobs]
        for done, fut in enumerate(as_completed(futures), 1):
            name, status = fut.result()
            if status == "failed":
                failed.append(name)
            elapsed = time.time() - start
            print(f"{done}/{len(jobs)} {name}: {status} ({elapsed:.0f} s)", flush=True)
    print(f"failed: {failed or 'none'}")
    print(f"runtime: {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
