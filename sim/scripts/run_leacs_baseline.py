#!/usr/bin/env python

"""LEACS baseline: rank every static plan on the training node, then run the
winner on the held-out nodes.

Faithful LEACS (Barjami et al., SenSys '26) picks its capacitors and its
task-to-capacitor map at compile time, by simulating every candidate plan and
keeping the best. It never replans, and it wakes at V_max.

This script covers one runtime cell (RUNTIME) at one workload (A, B). The
experiment harness (python -m harness.runner presolve) does every cell.
"""

import csv
import itertools
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PySpice.Spice.NgSpice.Shared import NgSpiceCommandError

from sim.callback import LeacSimConfig, tasks_from_sm
from sim.models import (
    BonitoSource,
    CVCapacitor,
    LeacsCapacitor,
    SimulationPlotter,
    SimulationRunner,
    SMSink,
    capacitor_list,
)
from sim.state_machines import MATRSinkSM

# --- settings ---------------------------------------------------------------
# 1.0, 1.5, 2.2, 3.3, 4.7, 6.8 mF, two of each, as run_thimble_configs.py
CATALOG = capacitor_list(1e-3, 6.8e-3, decade="E6") * 2
CAP_LIMIT = 2  # LEACS's M
# A, B = 0.95, 0.03  # P(analyze -> measure), P(rx -> tx), as run_thimble_configs.py
A, B = 0.65, 0.25  # the altered chain; PLAN stays the a=0.95, b=0.03 ranking's winner
RUNTIME = dict(wake_rule="vmax", harvest_routing="fallback")  # vmax is LEACS's own rule
# "energy": wake at wake_margin (LeacSimConfig default 1.1) x one run, as Thimble
# RUNTIME = dict(wake_rule="energy", harvest_routing="fallback")
# True: charge every task's capacitor to the wake rule (V_max) before it starts,
# as LEACS's trace replay does; False: chain tasks on residual charge, as Thimble
# CHARGE_EVERY_TASK = True
CHARGE_EVERY_TASK = False
SOURCE = dict(downsample=10000)  # add filename=... for another Bonito source
# LEACS ranks on node0 and is tested on the held-out nodes, the ones
# run_thimble_configs.py uses
TRAIN_NODE, TEST_NODES = "node0", [f"node{i}" for i in range(1, 6)]
# TRAIN_NODE, TEST_NODES = "node2", ["node0", "node1", "node3"]
TRAIN_SEEDS, TEST_SEEDS = [100, 101], [1]
TRAIN_DURATION, TEST_DURATION = 1200, 3600  # simulated seconds
# None: rank every static plan on TRAIN_NODE first (264 runs here); a plan,
# e.g. ranking.csv's winner, skips the ranking.
PLAN = None
# PLAN = "0.2.2.2"  # Thimble standing's presolve split: measure 1.0 mF, rest 2.2 mF
# PLAN = "2.2.2.2"  # the doubled-catalog ranking winner (a=0.95, b=0.03, vmax)
# PLAN = "2222"  # the winner on the single catalog (one capacitor per value)


filepath = os.path.dirname(__file__)
# OUT = os.path.join(filepath, "..", "data", "submission", "leacs_vmax", "")
# one directory per wake rule: leacs_vmax/, leacs_energy/
OUT = os.path.join(
    filepath, "..", "data", "submission", f"leacs_{RUNTIME['wake_rule']}", ""
)

# Old filepaths for reference
# OUT = "/home/mwmaster/catch/thimble_sims/leacs_baseline_node0"
# OUT = "/home/mwmaster/catch/thimble_sims/leacs_baseline_node2"
# OUT = "/home/mwmaster/catch/thimble_sims/leacs_energy_node0"
# OUT = "/home/mwmaster/catch/thimble_sims/leacs_energy_node2"


class LeacsPlanConfig(LeacSimConfig):
    """LeacSimConfig that runs one fixed static plan and never replans.

    `plan` gives each task's capacitor index, in task order (for MATR measure,
    analyze, tx, rx), e.g. "2222" = every task on the 2.2 mF capacitor. LEACS never
    replans, so it has no airbag either. charge_every_task: see LeacSimConfig.
    """

    def __init__(self, plan, charge_every_task=False, **kwargs):
        super().__init__(
            replan_trigger="depth", replan_depth=-1, airbag=False, **kwargs
        )
        self.charge_every_task = charge_every_task
        idx = plan_indices(plan)
        K, N = len(self.caps), len(idx)
        z = np.zeros(K * (N + 1))
        for i, j in enumerate(idx):
            z[j] = z[K + i * K + j] = 1.0  # select capacitor j; assign task i to it
        self.set_plan(z)
        self.presolve_assignment = z.copy()  # the design-time plan is LEACS's
        self.sm.cap = self.caps[idx[0]]  # the node starts with the first task
        # LeacSimConfig hashed itself before the plan existed; without a rehash
        # every plan shares one cache key (the saved pickle's name), and the
        # first plan's results stand in for all the others.
        self.save_startup_hash()


def plan_indices(plan):
    """Capacitor index per task from a plan string: "2222", or "8.2.8.2" for
    catalogs with more than 10 capacitors."""
    return [int(j) for j in (plan.split(".") if "." in plan else plan)]


def static_plans(catalog, max_caps, tasks):
    """Every plan LEACS may choose for tasks: each task fits a full charge
    (leakage at V_max), at most max_caps capacitors. Returns (plan, n_caps,
    leakage W), in plan index order.

    Capacitors of equal value are interchangeable, so of the plans that put
    each task on the same value and share capacitors between the same tasks
    (e.g. "2.2.2.2" and "8.8.8.8"), only the first in index order is kept: the
    one that uses each value's lowest-index copies, in order of first use.

    Plans are built per board (a multiset of at most max_caps values), not by
    scanning all len(catalog)**len(tasks) index tuples, so 16 tasks enumerate
    in seconds."""
    full = []
    for C in catalog:
        cv = CVCapacitor(C)
        c = LeacsCapacitor(C, v_min=cv.v_min, v_max=cv.v_max)
        c.voltage = c.v_max
        full.append(c)
    fits = [
        [
            (c.leakage * c.voltage + t.cost) * t.duration <= c.energy - c.min_energy
            for c in full
        ]
        for t in tasks
    ]
    copies = {}  # value -> its capacitor indices, lowest first
    for j, C in enumerate(catalog):
        copies.setdefault(C, []).append(j)
    found = []
    for m in range(1, max_caps + 1):
        for board_values in itertools.combinations_with_replacement(sorted(copies), m):
            counts = {v: board_values.count(v) for v in set(board_values)}
            if any(k > len(copies[v]) for v, k in counts.items()):
                continue
            board = [j for v, k in counts.items() for j in copies[v][:k]]
            options = [[j for j in board if fits[i][j]] for i in range(len(tasks))]
            for p in itertools.product(*options):
                # every board capacitor runs a task; equal-value copies are
                # first used lowest index first
                if len(set(p)) == m and _first_copies(p, catalog, copies):
                    found.append(p)
    sep = "" if len(catalog) <= 10 else "."
    plans = []
    for p in sorted(found):
        used = set(p)
        leak = sum(full[j].leakage * full[j].voltage for j in used)
        plans.append((sep.join(map(str, p)), len(used), leak))
    return plans


def _first_copies(p, catalog, copies):
    """Whether plan p uses each value's copies in index order of first use."""
    used = {}  # value -> copies of it seen so far
    for j in dict.fromkeys(p):  # capacitors in order of first use
        k = used.get(catalog[j], 0)
        if j != copies[catalog[j]][k]:
            return False
        used[catalog[j]] = k + 1
    return True


def make_config(plan, node, seed, duration):
    return LeacsPlanConfig(
        plan=plan,
        charge_every_task=CHARGE_EVERY_TASK,
        src=BonitoSource(name=node, duration=duration, **SOURCE),
        caps=[CVCapacitor(C) for C in CATALOG],
        sink=SMSink(MATRSinkSM(a=A, b=B, seed=seed)),
        p_lines=2,
        name=f"leacs_{plan}/{node}/seed{seed}",
        cap_limit=CAP_LIMIT,
        **RUNTIME,
    )


def tasks_per_hour(results, duration):
    """Completed tasks per hour: depth counts task-to-task transitions."""
    return [r.config.depth * 3600 / duration for r in results]


def run_batch(configs, save=False):
    """Results of configs from SimulationRunner, as in run_thimble_configs.py;
    with save, runner.save() writes them to OUT. ngspice failing on one run
    fails the whole batch, so after a failure every config runs again in a
    runner of its own, and one that fails again gives None."""
    runner = SimulationRunner(configs, results_dir=OUT)
    try:
        results = runner.run(progress_bar=True)
    except NgSpiceCommandError:
        print("  ngspice failed in this batch; rerunning each run alone", flush=True)
        with ThreadPoolExecutor(len(configs)) as ex:
            return list(ex.map(lambda cfg: _run_alone(cfg, save), configs))
    if save:
        runner.save()
    return results


def _run_alone(cfg, save):
    runner = SimulationRunner([cfg], nproc=1, results_dir=OUT)
    try:
        res = runner.run(progress_bar=False)[0]
    except NgSpiceCommandError as e:
        print(f"  {cfg.name}: {e}; no result", flush=True)
        return None
    if save:
        runner.save()
    return res


def rank_plans():
    """Simulate every static plan on the training node with every training
    seed, in batches so the waveforms don't pile up in memory. Ranking runs
    are not saved. A plan that fails on any seed is left out of the ranking."""
    plans = static_plans(CATALOG, CAP_LIMIT, tasks_from_sm(MATRSinkSM))
    jobs = [(p, seed) for p, _, _ in plans for seed in TRAIN_SEEDS]
    print(f"ranking {len(plans)} plans x {len(TRAIN_SEEDS)} seeds on {TRAIN_NODE}")
    scores, batch = {}, os.cpu_count() or 4
    for k in range(0, len(jobs), batch):
        chunk = jobs[k : k + batch]
        results = run_batch(
            [make_config(p, TRAIN_NODE, s, TRAIN_DURATION) for p, s in chunk]
        )
        for (p, _), res in zip(chunk, results):
            tph = None if res is None else tasks_per_hour([res], TRAIN_DURATION)[0]
            scores.setdefault(p, []).append(tph)
        print(f"  {min(k + batch, len(jobs))}/{len(jobs)}", flush=True)
    failed = {p for p, v in scores.items() if None in v}
    if failed:
        print(f"  left out, ngspice failed: {', '.join(sorted(failed))}")
    # highest mean throughput, then fewer capacitors, then less leakage
    ranked = sorted(
        (r for r in plans if r[0] not in failed),
        key=lambda r: (-np.mean(scores[r[0]]), r[1], r[2]),
    )
    with open(os.path.join(OUT, "ranking.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            ["plan", "n_caps", "leak_W", "tasks_per_h"]
            + [f"seed{s}" for s in TRAIN_SEEDS]
        )
        for p, n, leak in ranked:
            w.writerow(
                [p, n, f"{leak:.3e}", f"{np.mean(scores[p]):.1f}"]
                + [f"{v:.1f}" for v in scores[p]]
            )
        for p, n, leak in (r for r in plans if r[0] in failed):
            w.writerow(
                [p, n, f"{leak:.3e}", "failed"]
                + ["failed" if v is None else f"{v:.1f}" for v in scores[p]]
            )
    for p, n, _ in ranked[:5]:
        print(f"  {p}  {n} cap(s)  {np.mean(scores[p]):7.1f} tasks/h")
    return ranked[0][0]


def main():
    start = time.time()
    os.makedirs(OUT, exist_ok=True)  # ranking.csv and the saved test runs
    best = PLAN or rank_plans()
    print(f"LEACS plan: {best}")

    configs = [
        make_config(best, node, seed, TEST_DURATION)
        for node in TEST_NODES
        for seed in TEST_SEEDS
    ]
    results = run_batch(configs, save=True)
    done = [r for r in results if r is not None]
    for cfg, res in zip(configs, results):
        tph = (
            "failed"
            if res is None
            else f"{tasks_per_hour([res], TEST_DURATION)[0]:.1f} tasks/h"
        )
        print(f"  {cfg.name}: {tph}")
    print(
        f"mean: {np.mean(tasks_per_hour(done, TEST_DURATION)):.1f} tasks/h over {len(done)} runs; runtime {time.time() - start:.0f} s"
    )
    # plotter = SimulationPlotter()
    # plotter.plot_multiple_ts(done)
    # plotter.show()


if __name__ == "__main__":
    main()
