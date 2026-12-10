#!/usr/bin/env python

"""Dose-response sweep on one Bonito source: LEACS's ranked plan vs. Thimble
over a 5x5 grid of workloads (a, b).

LEACS: the top-ranked plan for each wake rule from run_source.py's results for
this source, which ranked every static plan at the grid's center, a = b = 0.5,
on the training node. It keeps that plan at every grid point, as a
compile-time plan would when the workload drifts. Thimble's model uses the
true (a, b) at each point.

Every arm runs on every held-out node with SEEDS, which are new relative to
run_source.py's (100, 101 for ranking; 1, 2, 3 for evaluation). For a given
seed and grid point, every arm walks the same task sequence (common random
numbers), so arms can be compared run by run.

Settings shared with the main experiment (catalog, Thimble arms, routing,
downsampling, cache tag, the LEACS and Thimble config classes) are imported
from run_source.py, so the two can't drift apart. Run this from the same
directory as run_source.py.

Outputs, in OUT_ROOT/sweep_<name>:
  progress.jsonl         one record per finished run, with tasks/h and reports/h
  results/<hash>.pkl     every run's SimulationResults
  summary.csv            per (wake, a, b, arm): runs, mean tasks/h, mean
                         relative to LEACS, wins/ties/losses
Resumable as run_source.py is: rerun after a crash and finished runs are
skipped. Pickles are written to a temporary file and renamed, so a crash can't
leave a cut-off one; a cut-off pickle from an earlier version is deleted and
its run simulated again. The 3x3 corner-edge-center points run first, so a partial sweep
still covers the coarse grid.

    python run_sweep.py --dry-run     # plans, counts and batches; runs nothing
    python run_sweep.py
"""

import argparse
import csv
import hashlib
import itertools
import json
import os
import pickle
import time

import numpy as np

import run_source as rs
from sim.models import BonitoSource, CVCapacitor, SimulationRunner, SMSink
from sim.state_machines import MATRSinkSM

# --- settings ---------------------------------------------------------------
FILENAME = "pwr_cars.h5"
LEVELS = [0.05, 0.275, 0.5, 0.725, 0.95]          # a and b; nests the 3x3 grid {0.05, 0.5, 0.95}
COARSE = {0.05, 0.5, 0.95}                        # these points run first
CENTER = (0.5, 0.5)                               # where LEACS was ranked
SEEDS = [201, 202]                                # new: run_source.py used 100, 101 and 1, 2, 3
DURATION = 3600                                   # simulated seconds, as run_source.py's evaluation
WAKE_RULES = ["vmax", "energy"]
ARMS = ["thimble_noreplan", "thimble_depth", "thimble_risk"]   # keys of run_source.ARMS; drop any to save runs
OUT_ROOT = rs.OUT_ROOT


# --- configs ----------------------------------------------------------------
def key_config(cfg, job):
    """As run_source.key_config, with this job's (a, b): fold the job's own
    settings into cfg.startup_hash so runs differing only in them never share
    a cached result."""
    settings = dict(kind=job["kind"], plan=job.get("plan"), wake=job["wake"], routing=rs.ROUTING,
                    a=job["a"], b=job["b"], arm=rs.ARMS.get(job["kind"]), cap_limit=rs.CAP_LIMIT,
                    tag=rs.CACHE_TAG)
    text = cfg.startup_hash + json.dumps(settings, sort_keys=True)
    cfg.startup_hash = hashlib.sha256(text.encode()).hexdigest()
    cfg.name = job["name"]
    return cfg


def make_config(job):
    common = dict(
        src=BonitoSource(filename=job["file"], name=job["node"], duration=job["duration"], **rs.SOURCE),
        caps=[CVCapacitor(C) for C in rs.CATALOG],
        sink=SMSink(MATRSinkSM(a=job["a"], b=job["b"], seed=job["seed"])),
        p_lines=2, wake_rule=job["wake"], harvest_routing=rs.ROUTING,
    )
    if job["kind"] == "leacs":
        cfg = rs.LeacsPlanConfig(plan=job["plan"], **common)
    else:
        cfg = rs.ThimbleConfig(**rs.ARMS[job["kind"]], **common)
    return key_config(cfg, job)


def pickle_path(sweep, cfg):
    return os.path.join(sweep.results, f"{cfg.startup_hash}.pkl")


def drop_unreadable(sweep, cfg):
    """SimulationRunner loads a cached pickle before simulating, and fails the
    whole batch if the pickle is cut off (a crash during save). Delete such a
    pickle so the run is simulated again."""
    path = pickle_path(sweep, cfg)
    if not os.path.exists(path):
        return
    try:
        with open(path, "rb") as fh:
            pickle.load(fh)
    except Exception as exc:                       # EOFError, UnpicklingError, ...
        print(f"  deleting unreadable {os.path.basename(path)} ({type(exc).__name__}); "
              f"rerunning {cfg.name}")
        os.remove(path)


def save_atomic(sweep, configs, results):
    """As SimulationRunner.save(), but each pickle is written to a temporary
    file and renamed, so a crash leaves either the old state or a whole file."""
    for cfg, res in zip(configs, results):
        path = pickle_path(sweep, cfg)
        with open(path + ".tmp", "wb") as fh:
            pickle.dump(res, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(path + ".tmp", path)


def run_jobs(sweep, jobs):
    """Run the jobs not yet finished, in batches of one per core: results to
    the results directory first, then the progress line."""
    done = rs.load_progress(sweep.progress)
    todo = [j for j in jobs if j["name"] not in done]
    print(f"  {len(jobs) - len(todo)} of {len(jobs)} already done")
    batch = os.cpu_count() or 4
    for k in range(0, len(todo), batch):
        chunk = todo[k:k + batch]
        configs = [make_config(j) for j in chunk]
        for cfg in configs:
            drop_unreadable(sweep, cfg)            # only runs not yet recorded get here
        runner = SimulationRunner(configs, results_dir=sweep.results)
        results = runner.run(progress_bar=True)    # loads any cached pickle
        save_atomic(sweep, configs, results)
        for j, res in zip(chunk, results):
            rec = dict(j)
            rec["tasks_per_h"], rec["reports_per_h"] = rs.throughput(res.events, j["duration"])
            rs.record(sweep.progress, rec)
        print(f"  {min(k + batch, len(todo))}/{len(todo)}")
    done = rs.load_progress(sweep.progress)
    return [done[j["name"]] for j in jobs]


# --- the sweep ----------------------------------------------------------------
def leacs_plans(main):
    """LEACS's top-ranked plan per wake rule, from run_source.py's ranking CSVs."""
    valid = {p for p, _, _ in rs.static_plans(rs.CATALOG, rs.CAP_LIMIT)}
    plans = {}
    for wake in WAKE_RULES:
        path = os.path.join(main.out, f"ranking_{wake}.csv")
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} not found: run run_source.py on {FILENAME} first")
        with open(path, newline="") as fh:
            top = next(csv.DictReader(fh))
        if top["plan"] not in valid:
            raise ValueError(f"{path}: top plan {top['plan']!r} is not a static plan of this catalog")
        plans[wake] = top["plan"]
        print(f"[{wake}] LEACS plan {top['plan']} ({top['tasks_per_h']} tasks/h on {main.train} at a = b = 0.5)")
    return plans


def grid_points():
    """All 25 points, the coarse 3x3 first, each set in row order."""
    points = list(itertools.product(LEVELS, repeat=2))
    return sorted(points, key=lambda p: (not (p[0] in COARSE and p[1] in COARSE), p))


def build_jobs(main, plans):
    jobs = []
    for (a, b), wake, node, seed in itertools.product(grid_points(), WAKE_RULES, main.test, SEEDS):
        base = dict(phase="sweep", file=main.file, wake=wake, a=a, b=b, node=node, seed=seed, duration=DURATION)
        point = f"{wake}/a{a:.3f}_b{b:.3f}"
        jobs.append(dict(base, name=f"{point}/leacs_{plans[wake]}/{node}/seed{seed}", kind="leacs",
                         plan=plans[wake]))
        jobs += [dict(base, name=f"{point}/{arm}/{node}/seed{seed}", kind=arm) for arm in ARMS]
    return jobs


def summarize(sweep, rows):
    """Per (wake, a, b, arm): runs, mean tasks/h, mean relative to LEACS
    (mean / LEACS mean - 1, pooled over nodes and seeds, so zero-task runs
    count), and wins/ties/losses paired on node and seed."""
    leacs = {(r["wake"], r["a"], r["b"], r["node"], r["seed"]): r["tasks_per_h"]
             for r in rows if r["kind"] == "leacs"}
    out = []
    for wake, (a, b), kind in itertools.product(WAKE_RULES, sorted(set(grid_points())), ["leacs"] + ARMS):
        rs_ = [r for r in rows if (r["wake"], r["a"], r["b"], r["kind"]) == (wake, a, b, kind)]
        if not rs_:
            continue
        mean = float(np.mean([r["tasks_per_h"] for r in rs_]))
        ref = [leacs[(wake, a, b, r["node"], r["seed"])] for r in rs_]
        diff = [r["tasks_per_h"] - x for r, x in zip(rs_, ref)]
        row = dict(wake=wake, a=a, b=b, arm=kind, runs=len(rs_), tasks_per_h=mean,
                   leacs_zero_runs=sum(x == 0 for x in ref))
        if kind != "leacs":
            row.update(vs_leacs=mean / np.mean(ref) - 1 if np.mean(ref) else float("nan"),
                       wins=sum(d > 0 for d in diff), ties=sum(d == 0 for d in diff),
                       losses=sum(d < 0 for d in diff))
        out.append(row)
    fields = ["wake", "a", "b", "arm", "runs", "tasks_per_h", "vs_leacs", "wins", "ties", "losses",
              "leacs_zero_runs"]
    with open(os.path.join(sweep.out, "summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(out)
    # one grid per wake rule and arm: rows b (top = largest), columns a
    for wake, arm in itertools.product(WAKE_RULES, ARMS):
        cells = {(o["a"], o["b"]): o.get("vs_leacs") for o in out if (o["wake"], o["arm"]) == (wake, arm)}
        print(f"\n[{wake}] {arm} vs LEACS, mean relative throughput; rows b, columns a")
        print("  b \\ a " + "".join(f"{a:>8}" for a in LEVELS))
        for b in reversed(LEVELS):
            vals = [cells.get((a, b)) for a in LEVELS]
            print(f"  {b:5}  " + "".join("     n/a" if v is None or np.isnan(v) else f"{v:+8.0%}" for v in vals))


def main(dry_run=False):
    start = time.time()
    main_site = rs.source_setup(FILENAME)               # run_source.py's outputs for this source
    name = main_site.name
    sweep = argparse.Namespace(out=os.path.join(OUT_ROOT, f"sweep_{name}"))
    sweep.results = os.path.join(sweep.out, "results")
    sweep.progress = os.path.join(sweep.out, "progress.jsonl")
    print(f"[{name}] {FILENAME}: held-out {', '.join(main_site.test)}; LEACS ranked on {main_site.train} "
          f"-> {sweep.out}")
    plans = leacs_plans(main_site)
    jobs = build_jobs(main_site, plans)
    per_point = len(WAKE_RULES) * len(main_site.test) * len(SEEDS) * (1 + len(ARMS))
    batch = os.cpu_count() or 4
    print(f"{len(LEVELS) ** 2} points x {per_point} runs = {len(jobs)} runs of {DURATION} s, "
          f"in batches of {batch} ({-(-len(jobs) // batch)} batches)")
    if dry_run:
        return
    os.makedirs(sweep.results, exist_ok=True)
    rows = run_jobs(sweep, jobs)
    summarize(sweep, rows)
    print(f"runtime {time.time() - start:.0f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Dose-response sweep over (a, b): LEACS's ranked plan vs. Thimble.")
    ap.add_argument("--dry-run", action="store_true", help="print plans and run counts; run nothing")
    main(ap.parse_args().dry_run)
