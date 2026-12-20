#!/usr/bin/env python

"""Run Thimble (LeacSimConfig) on random N-task Markov chains, node1 to node5.

Each chain comes from sim.chains.random_sink(n, epsilon): n tasks with energies
log-uniform in 1-15 mJ and transitions P = (1 - epsilon) * cycle + epsilon *
random rows, so epsilon sweeps the workload from a fixed cycle (0) to random
successors (1). One chain seed for every (n, epsilon): for a given n the tasks
(energies, durations) are the same at every epsilon, and only P changes.

Every (n, epsilon, node) runs two variants, a static plan (the presolve's map
for the whole hour) and depth replanning every 2 transitions. The other
LeacSimConfig options match run_thimble_configs.py (see its docstring).

Runs go through a queue of os.cpu_count() workers: each worker runs one
simulation, saves it to data/chains/ and takes the next, so a slow run (node5
runs about 3x slower than the others) holds up only its own worker, and the
waveforms do not pile up in memory. The slowest node's runs start first, so
they do not trail at the end. (Not under data/submission/: pickle_read.py's
default glob and MATR baseline cover the submission runs; read these with
pickle_read.py 'chains/**/*.pkl' --baseline ...) A run ngspice fails on is
reported and skipped. Saved runs are cached: rerunning the script skips them
without loading them.
"""

import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from PySpice.Spice.NgSpice.Shared import NgSpiceCommandError

from sim.callback import LeacSimConfig
from sim.chains import random_sink
from sim.models import (
    BonitoSource,
    CVCapacitor,
    SimulationRunner,
    SMSink,
    capacitor_list,
)

N_TASKS = (4, 8, 16)
EPSILONS = (0.0, 0.2, 0.5, 1.0)
CHAIN_SEED = 1  # random_chain: task energies, durations and the rows of R
SINK_SEED = 1  # the node's successor draws
NODES = [f"node{i}" for i in range(1, 6)]  # node0 is LEACS's training node
SLOW_NODES = ("node5",)  # queued first: about 3x the wall time of the others
DURATION = 3600  # simulated seconds
SOURCE = dict(downsample=10000)  # add filename=... for another Bonito source
# E6 catalog, millifarad decade, two of each: 1.0, 1.5, 2.2, 3.3, 4.7, 6.8 mF
CATALOG = capacitor_list(1e-3, 6.8e-3, decade="E6") * 2

# as run_thimble_configs.py
COMMON = dict(
    p_lines=2,
    cap_limit=2,
    qp_weighting="standing",
    standing_time=None,
    replan_trigger="depth",
    forecast_horizon=1,
    forecast_risk=0.0,
    visit_rule="exp",
    visit_depth=1,
    certificate="mixed",
    freeze_board=False,
    cover_board=False,
    replan_fallback="presolve",
    wake_rule="vmax",
    wake_margin=1.1,
    harvest_routing="fallback",
    charge_band=0.05,
    sigma_max=None,
    airbag=False,
)
VARIANTS = {
    "static": dict(replan_depth=-1),  # the depth trigger never fires
    "replan": dict(replan_depth=2),
}

filepath = os.path.dirname(__file__)
OUT = os.path.join(filepath, "..", "data", "chains", "")


def make_config(n, epsilon, node, variant, duration=DURATION):
    return LeacSimConfig(
        src=BonitoSource(name=node, duration=duration, **SOURCE),
        caps=[CVCapacitor(C) for C in CATALOG],
        sink=SMSink(random_sink(n, epsilon, seed=CHAIN_SEED, sink_seed=SINK_SEED)),
        name=f"n{n}_eps{epsilon:g}_{variant}/{node}",
        **COMMON,
        **VARIANTS[variant],
    )


# Fixed batches of os.cpu_count(): a batch waited on its slowest run (node5).
# def run_batch(configs):
#     """Run and save configs; after an ngspice failure, rerun each alone.
#     Returns the results, None for a run that failed alone."""
#     runner = SimulationRunner(configs, results_dir=OUT)
#     try:
#         results = runner.run(progress_bar=True)
#     except NgSpiceCommandError:
#         print("  ngspice failed in this batch; rerunning each run alone", flush=True)
#         with ThreadPoolExecutor(len(configs)) as ex:
#             return list(ex.map(_run_alone, configs))
#     runner.save()
#     return results


def run_one(job):
    """Run and save one (n, epsilon, node, variant). Returns (name, status),
    status "cached" if its pickle exists, "failed" if ngspice failed, else
    its transition count."""
    cfg = make_config(*job)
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


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    jobs = [
        (n, eps, node, variant)
        for n in N_TASKS
        for eps in EPSILONS
        for variant in VARIANTS
        for node in NODES
    ]
    jobs.sort(key=lambda job: job[2] not in SLOW_NODES)  # stable: slow nodes first
    print(f"{len(jobs)} runs: n={N_TASKS}, epsilon={EPSILONS}, {len(NODES)} nodes")
    start, failed = time.time(), []
    # start, batch, failed = time.time(), os.cpu_count() or 4, []
    # for k in range(0, len(jobs), batch):
    #     chunk = jobs[k : k + batch]
    #     configs = [make_config(*job) for job in chunk]
    #     for cfg, res in zip(configs, run_batch(configs)):
    #         if res is None:
    #             failed.append(cfg.name)
    #         else:
    #             print(f"  {cfg.name}: {res.config.depth} transitions", flush=True)
    #     print(f"{min(k + batch, len(jobs))}/{len(jobs)} done", flush=True)
    with ThreadPoolExecutor(os.cpu_count() or 4) as ex:
        futures = [ex.submit(run_one, job) for job in jobs]
        for done, fut in enumerate(as_completed(futures), 1):
            name, status = fut.result()
            if status == "failed":
                failed.append(name)
            elapsed = time.time() - start
            print(f"{done}/{len(jobs)} {name}: {status} ({elapsed:.0f} s)", flush=True)
    print(f"failed: {failed or 'none'}")
    print(f"runtime: {time.time() - start:.0f} s")
