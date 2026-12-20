#!/usr/bin/env python3
"""Load simulation result pickles into flat records for comparing runs.

Each pickle becomes a Run: the parameters that define it (RunParams, frozen
and hashable, so runs group by it) and what it produced (event counts,
energies, controller counters, plans). Loading drops the traces, so every run
fits in memory at once. Unpickling needs the `sim` package importable (the
project venv).

    ./pickle_read.py                            # every submission/**/*.pkl
    ./pickle_read.py 'submission/thimble/*.pkl' --plot thimble.png
    ./pickle_read.py --baseline sigma_max=0.0025,airbag=False

The script prints a report and saves a figure comparing the variants (runs
grouped by every varying parameter but trace and node): each run's percent
change from the baseline variant's run on the same source.

As a module:

    runs = load_runs("submission/thimble/*.pkl")
    to_frame(runs)                              # one row per run
    varying(runs)                               # parameters that differ
    compare(runs, by=["airbag", "sigma_max"])   # metric means per group
    diff(runs[0], runs[1])                      # fields that differ
    plot_variants(runs).savefig("variants.png") # % change vs BASELINE
"""

from __future__ import annotations

import argparse
import glob
import math
import pickle
import textwrap
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, fields

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from sim.callback import LeacSimConfig

PASS_FAIL = ("replan", "airbag")  # events counted as <name>_pass / <name>_fail
ASSIGNER_PARAMS = {
    "certificate",
    "freeze_board",
    "cover_board",
    "max_replan_depth",
    "standing_time",
}
DERIVED_PARAMS = {
    "planner",
    "leacs_plan",
    "trace",
    "node",
    "duration",
    "chain",
    "n_tasks",
    "farads",
    "a",
    "b",
}
SOURCE_PARAMS = ("trace", "node")  # compare() averages over these by default
SHORT = {  # report headers (energies in mJ there); events lose their n_ prefix
    "src_energy": "src_mJ",
    "sink_energy": "sink_mJ",
    "cap_energy": "cap_mJ",
    "diff_energy": "diff_mJ",
    "replan_fallbacks": "fallbacks",
    "airbag_replans": "airbag_rp",
    "presolve_plan": "plan0",
}
PLOT_METRICS = {  # plot_variants panels: result -> title
    "sink_energy": "energy to sink",
    "src_energy": "energy harvested",
    "depth": "task transitions",
    "full_lap": "completed cycles (rx→measure)",
    "n_wake": "wakes",
    "n_replan_pass": "replans that succeeded",
    "replan_fallbacks": "replans that failed",
    "airbag_replans": "airbag replans",
    "n_airbag_fail": "airbag: task paused",
    "n_airbag_pass": "airbag: task saved",
}
# variant, by displayed value
# BASELINE = {"planner": "leacs", "leacs_plan": "2.2.2.2"}
BASELINE = {
    "planner": "leacs",
    "leacs_plan": "2.2.2.2",
    "charge_every_task": "False",
    "a": "0.65",
    "wake_rule": "vmax",
}
QC_LIMITS = {  # energy checks: a run passes when each value is at most its limit
    "harvest_ratio": 1.01,  # harvested / trace energy
    "excess_frac": 0.01,  # energy delivered above the trace power, / trace energy
    "r_src_low_s": 1.0,  # s with source resistance < 1 ohm, i.e. an ideal supply
    "energy_created_mJ": 1.0,  # mJ by which losses ever go negative
    "cap_overshoot_V": 0.15,  # V a capacitor rises above its v_max
    "v_src_over_V": 0.01,  # V the source node rises above the source voltage
}


class _Unpickler(pickle.Unpickler):
    """Config classes defined in a run script (run_leacs_baseline.py's
    LeacsPlanConfig) pickle as __main__.<name>. They all subclass
    LeacSimConfig, so they load as LeacSimConfig subclasses of that name."""

    classes: dict[str, type] = {}

    def find_class(self, module, name):
        if module == "__main__":
            return self.classes.setdefault(name, type(name, (LeacSimConfig,), {}))
        return super().find_class(module, name)


@dataclass(frozen=True)
class RunParams:
    """What defines a run. Run names repeat across variants; these do not."""

    planner: str  # "leacs" (LeacsPlanConfig: one fixed plan) or "thimble"
    leacs_plan: str | None  # LEACS's fixed plan (plan_string); None for thimble
    trace: str  # trace file
    node: str  # node within the trace file
    duration: float  # s
    farads: tuple[float, ...]  # capacitor bank
    chain: str  # sink chain label: "MATR" or e.g. "rand-n6-eps0.2-s3"
    n_tasks: int  # tasks in the sink chain
    a: float | None  # MATR chain: P(analyze -> measure); None for other chains
    b: float | None  # MATR chain: P(rx -> tx); None for other chains
    p_lines: int
    cap_limit: int
    replan_depth: int
    harvest_routing: str
    charge_band: float
    qp_weighting: str
    replan_trigger: str
    forecast_horizon: int
    forecast_risk: float
    visit_rule: str
    visit_depth: int
    certificate: str
    freeze_board: bool
    cover_board: bool
    replan_fallback: str
    wake_rule: str
    wake_margin: float
    sigma_max: float | None
    max_replan_depth: int
    standing_time: float | None  # s, qp_weighting "standing" only
    chain_estimate: str | tuple[float, float]
    a_window: int
    b_window: int
    a_prior: tuple[float, float]
    b_prior: tuple[float, float]
    airbag: bool
    charge_every_task: bool  # every task waits for its capacitor to meet the wake rule

    @classmethod
    def from_config(cls, cfg) -> RunParams:
        src = cfg.src
        leacs = type(cfg).__name__ == "LeacsPlanConfig"
        a = cfg.assigner
        kw = {
            "planner": "leacs" if leacs else "thimble",
            "leacs_plan": plan_string(cfg.presolve_assignment, a.K, a.N)
            if leacs
            else None,
            "trace": src.filename,
            "node": src.name,
            "duration": float(src.duration),
            "farads": tuple(cfg.farads()),
            # pickles from before the N-task sink have no chain name or tasks
            "chain": getattr(cfg.sm, "name", "MATR"),
            "n_tasks": len(cfg.sm.tasks) if hasattr(cfg.sm, "tasks") else 4,
            "a": getattr(cfg.sm, "a", None),
            "b": getattr(cfg.sm, "b", None),
        }
        for f in fields(cls):
            if f.name in ASSIGNER_PARAMS:
                kw[f.name] = getattr(cfg.assigner, f.name)
            elif f.name not in DERIVED_PARAMS:
                kw[f.name] = getattr(cfg, f.name)
        return cls(**kw)


PARAM_NAMES = [f.name for f in fields(RunParams)]


@dataclass(frozen=True)
class EnergyChecks:
    """Energy bookkeeping of one run, from its traces. The QC_LIMITS fields
    catch energy the simulator invents (the source acting as an ideal supply,
    negative losses, voltages past their limits); the rest say where the
    harvested energy went."""

    trace_J: float  # energy the trace offered: the set source power, integrated
    losses_J: float  # harvested - to sink - change in capacitor energy
    leakage_J: float  # capacitor leakage by the 0.01 C V model (LEACS Eq. 2)
    harvest_ratio: float
    excess_frac: float
    r_src_low_s: float
    energy_created_mJ: float
    cap_overshoot_V: float
    v_src_over_V: float

    @classmethod
    def from_results(cls, res) -> EnergyChecks:
        ts = res.ts
        t = np.asarray(ts["time"])
        dt = np.diff(t)
        p_set = np.asarray(ts["pwr_src"])
        e_src = np.asarray(ts["e_src"])
        e_caps = np.asarray(ts["e_sum_caps"])
        trace = float(np.sum(0.5 * (p_set[1:] + p_set[:-1]) * dt))
        # per step, energy delivered beyond the larger of the two set powers
        excess = np.clip(
            np.diff(e_src) - np.maximum(p_set[1:], p_set[:-1]) * dt, 0, None
        )
        losses = e_src - np.asarray(ts["e_sink"]) - (e_caps - e_caps[0])
        volts = [np.asarray(v) for v in ts["capacitors"]]
        leakage = sum(
            np.trapezoid(np.maximum(0.01 * c.farads * v, c.leak_floor) * v, t)
            for c, v in zip(res.caps, volts)
        )
        return cls(
            trace_J=trace,
            losses_J=float(losses[-1]),
            leakage_J=float(leakage),
            harvest_ratio=float(e_src[-1] / trace),
            excess_frac=float(excess.sum() / trace),
            r_src_low_s=float(dt[np.asarray(ts["r_src"])[:-1] < 1].sum()),
            energy_created_mJ=float(max(0.0, -losses.min()) * 1e3),
            cap_overshoot_V=float(
                max(v.max() - c.v_max for c, v in zip(res.caps, volts))
            ),
            v_src_over_V=float(np.max(ts["v_src"]) - res.config.src.voltage),
        )

    def failures(self) -> list[str]:
        """Checks past their QC_LIMITS (NaN fails)."""
        return [k for k, lim in QC_LIMITS.items() if not getattr(self, k) <= lim]


CHECK_NAMES = [f.name for f in fields(EnergyChecks)]


@dataclass(frozen=True)
class Run:
    """One pickle: its parameters and what the run produced."""

    path: str
    hash: str  # config startup hash, the pickle's file name
    name: str
    params: RunParams
    # by name; PASS_FAIL events split by their failed flag. Task transitions
    # (<task>2<task>) only for MATR: a generic chain has up to n(n-1) of
    # them, and depth already counts them.
    events: Counter[str]
    src_energy: float  # J
    sink_energy: float
    cap_energy: float
    diff_energy: float
    depth: int  # task transitions
    full_lap: int  # rx -> measure transitions
    replan_fallbacks: int
    airbag_replans: int
    forecast_checks: int
    forecast_triggers: int
    forecast_gated: int
    board: tuple[float, ...]  # farads of the capacitors the plan uses
    presolve_plan: (
        str  # each task's capacitor index, e.g. "2399" ("2.3.9.11" if K > 10)
    )
    plan: str  # the same at the end of the run
    checks: EnergyChecks

    @classmethod
    def load(cls, path: str) -> Run:
        with open(path, "rb") as f:
            res = _Unpickler(f).load()
        cfg = res.config
        a = cfg.assigner
        params = RunParams.from_config(cfg)
        moves = (
            set()
            if params.chain == "MATR"
            else {f"{s.name}2{t.name}" for s in cfg.sm.tasks for t in cfg.sm.tasks}
        )
        return cls(
            path=path,
            hash=cfg.startup_hash,
            name=res.name,
            params=params,
            events=Counter(
                f"{e.name}_{'fail' if e.failed else 'pass'}"
                if e.name in PASS_FAIL
                else e.name
                for e in res.events
                if e.name not in moves
            ),
            src_energy=float(res.src_energy),
            sink_energy=float(res.sink_energy),
            cap_energy=float(res.cap_energy),
            diff_energy=float(res.diff_energy),
            depth=cfg.depth,
            full_lap=cfg.full_lap,
            replan_fallbacks=cfg.replan_fallbacks,
            airbag_replans=cfg.airbag_replans,
            forecast_checks=cfg.forecast_checks,
            forecast_triggers=cfg.forecast_triggers,
            forecast_gated=cfg.forecast_gated,
            board=tuple(res.farads[i] for i in np.flatnonzero(a.board)),
            presolve_plan=plan_string(cfg.presolve_assignment, a.K, a.N),
            plan=plan_string(cfg.assignment, a.K, a.N),
            checks=EnergyChecks.from_results(res),
        )

    def row(self) -> dict:
        """Flat record: identity, parameters, metrics, energy checks, then
        events as n_<name>."""
        row = {"hash": self.hash, "name": self.name, **asdict(self.params)}
        for f in fields(self):
            if f.name not in ("path", "hash", "name", "params", "events", "checks"):
                row[f.name] = getattr(self, f.name)
        row.update(asdict(self.checks))
        row.update((f"n_{k}", v) for k, v in sorted(self.events.items()))
        return row


def plan_string(z, K: int, N: int) -> str:
    """Each task's capacitor index from a solver assignment vector: digits
    (e.g. "3232") while the catalog has at most 10 capacitors, dot-separated
    beyond that (e.g. "8.2.8.2"), where single digits would be ambiguous."""
    rows = np.asarray(z, dtype=float)[K : K + N * K].reshape(N, K)
    return ("" if K <= 10 else ".").join(str(i) for i in rows.argmax(axis=1))


def load_runs(
    pattern: str = "submission/**/*.pkl", workers: int | None = None
) -> list[Run]:
    """Every pickle matching the (recursive) glob, sorted by path. Workers
    unpickle in parallel and send back only the Run, never the traces."""
    paths = sorted(glob.glob(pattern, recursive=True))
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(Run.load, paths))


def to_frame(runs: list[Run]) -> pd.DataFrame:
    """One row per run, indexed by hash; events a run never logged count 0."""
    df = pd.DataFrame([r.row() for r in runs]).set_index("hash")
    ev = sorted(c for c in df.columns if c.startswith("n_"))
    df = df[[c for c in df.columns if c not in ev] + ev]
    df[ev] = df[ev].fillna(0).astype(int)
    return df


def varying(runs: list[Run]) -> list[str]:
    """Parameters that take more than one value across the runs."""
    return [p for p in PARAM_NAMES if len({getattr(r.params, p) for r in runs}) > 1]


def metric_columns(df: pd.DataFrame) -> list[str]:
    """Numeric results to tabulate and compare: not parameters, not checks."""
    skip = {*PARAM_NAMES, *CHECK_NAMES}
    return [c for c in df.select_dtypes("number").columns if c not in skip]


def variant_params(runs: list[Run]) -> list[str]:
    """Varying parameters that tell variants apart: all but trace and node."""
    return [p for p in varying(runs) if p not in SOURCE_PARAMS]


def compare(runs: list[Run], by: list[str] | None = None) -> pd.DataFrame:
    """Mean of every numeric metric per group of `by` parameters, with the
    group size n. By default the variant parameters, so each row is one
    variant averaged over the sources it ran on."""
    df = to_frame(runs)
    if by is None:
        by = variant_params(runs)
    metrics = metric_columns(df)
    if not by:
        return df[metrics].mean().to_frame("all").T.assign(n=len(df))
    g = df.groupby(by, dropna=False)
    return g[metrics].mean().assign(n=g.size())


def plot_variants(
    runs: list[Run],
    baseline: dict[str, str] = BASELINE,
    metrics: dict[str, str] = PLOT_METRICS,
) -> Figure:
    """One panel per metric: each run's percent change from the baseline
    variant's run on the same source. `baseline` picks that variant by the
    displayed value of its parameters and must match exactly one variant. A
    baseline parameter that every run shares only has to have that value; it
    does not narrow the choice.

    Variants run along x, each labelled with its variant parameters' values,
    top to bottom; the baseline's label is bold. Bars are each variant's mean
    change over the sources, error bars one standard deviation across them. A
    source whose baseline value is 0 has no change to show; metrics 0 in every
    baseline run get no panel and are named under the figure."""
    by = variant_params(runs)
    if not by:
        raise ValueError("every run belongs to one variant; nothing to compare")
    df = to_frame(runs)
    for p in sorted(set(baseline) - set(by)):
        if p not in df.columns:
            raise ValueError(f"baseline names {p!r}, not a run parameter")
        shared = str(_shown(df[p].iloc[0]))
        if shared != baseline[p]:
            raise ValueError(
                f"baseline {p}={baseline[p]}, but every run has {p}={shared}"
            )
    baseline = {p: v for p, v in baseline.items() if p in by}
    g = df.groupby(by, dropna=False)
    x = g.ngroup()
    keys = [k if isinstance(k, tuple) else (k,) for k in g.size().index]
    nv = len(keys)
    base_label = ", ".join(f"{p}={v}" for p, v in baseline.items())
    match = [
        i
        for i, k in enumerate(keys)
        if all(str(_shown(k[by.index(p)])) == v for p, v in baseline.items())
    ]
    if len(match) != 1:
        raise ValueError(f"baseline {base_label} matches {len(match)} variants, not 1")
    base = match[0]

    labels = ["\n".join(str(_shown(v)) for v in k) for k in keys]
    if df["trace"].nunique() == 1:
        source = df["node"]
    else:
        source = df["trace"] + ":" + df["node"]

    changes = {}  # title -> source x variant percent change
    skipped = []
    for m, title in metrics.items():
        if m not in df.columns:
            continue
        y = df[m].groupby([source, x]).mean().unstack().reindex(columns=range(nv))
        ref = y[base].where(y[base] != 0)
        if ref.isna().all():
            skipped.append(title)
            continue
        changes[title] = (y.div(ref, axis=0) - 1) * 100
    if not changes:
        raise ValueError(f"every metric is 0 in the baseline {base_label}")

    panel_w = max(2.6, 0.7 * nv)  # inches; every variant needs room for its label
    max_cols = max(1, min(4, int(16 // panel_w)))  # keep the figure about 16 in wide
    nrows = math.ceil(len(changes) / max_cols)
    ncols = math.ceil(len(changes) / nrows)
    fig = Figure(
        figsize=(ncols * panel_w, 2.4 * nrows + 1.6),
        layout="constrained",
    )
    axes = fig.subplots(nrows, ncols, squeeze=False)
    for i, (ax, (title, pct)) in enumerate(zip(axes.flat, changes.items())):
        ax.bar(
            range(nv),
            pct.mean(),
            yerr=pct.std(),
            capsize=3,
            color="0.75",
            error_kw={"elinewidth": 0.8, "capthick": 0.8},
            label="mean over sources, error bars ±1 SD",
        )
        ax.axhline(0, color="0.3", lw=0.8)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
        ax.yaxis.set_major_formatter(PercentFormatter())
        bottom = i + ncols >= len(changes)
        ax.set_xticks(range(nv), labels if bottom else [])
        ax.tick_params(axis="x", labelsize=8)
        if bottom:
            ax.get_xticklabels()[base].set_fontweight("bold")
    for ax in axes.flat[len(changes) :]:
        ax.set_visible(False)
    handles, names = axes.flat[0].get_legend_handles_labels()
    fig.legend(
        handles, names, loc="outside upper center", ncol=len(names), frameon=False
    )
    xlabel = f"{' / '.join(by)}, top to bottom"
    if skipped:
        xlabel += f"\nno panel (0 in the baseline): {', '.join(skipped)}"
    fig.supxlabel(xlabel, fontsize=10)
    fig.supylabel(f"change from the same source's {base_label} run", fontsize=10)
    return fig


def diff(a: Run, b: Run) -> dict[str, tuple]:
    """Fields that differ between two runs, as name -> (a's value, b's value)."""
    ra, rb = a.row(), b.row()
    out = {}
    for k in dict.fromkeys([*ra, *rb]):
        va, vb = ra.get(k, 0), rb.get(k, 0)
        if va != vb:
            out[k] = (va, vb)
    return out


def _shown(v):
    """Parameter value for display: unset (None, or NaN once in pandas) as 'none'."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "none"
    return v


def _header(name: str) -> str:
    return SHORT.get(name, name.removeprefix("n_"))


def _result(v):
    """Result value for display, floats at the tables' precision."""
    return f"{v:.1f}" if isinstance(v, float) else v


def _table(df: pd.DataFrame) -> str:
    return df.to_string(float_format="{:.1f}".format)


def _wrapped(label: str, items: list[str]) -> str:
    return textwrap.fill(
        ", ".join(items),
        width=100,
        initial_indent=f"{label:<13}",
        subsequent_indent=" " * 13,
    )


def print_checks(runs: list[Run]) -> None:
    """Energy checks: each one's range over the runs against its limit, the
    share of losses that is capacitor leakage, then every failing run."""
    c = pd.DataFrame([asdict(r.checks) for r in runs])
    fails = {r.hash: r.checks.failures() for r in runs}
    table = pd.DataFrame(
        {
            "min": c[list(QC_LIMITS)].min(),
            "max": c[list(QC_LIMITS)].max(),
            "limit": pd.Series(QC_LIMITS),
            "failing": [sum(k in f for f in fails.values()) for k in QC_LIMITS],
        }
    )
    failing = [r for r in runs if fails[r.hash]]
    print(f"\nenergy checks: {len(runs) - len(failing)} of {len(runs)} runs pass")
    print(table.to_string(float_format="{:.3g}".format))
    share = c["leakage_J"] / c["losses_J"]
    print(f"leakage / losses: {share.min():.2f} to {share.max():.2f}")
    for r in failing:
        found = ", ".join(
            f"{k}={getattr(r.checks, k):.3g} (limit {QC_LIMITS[k]:g})"
            for k in fails[r.hash]
        )
        print(f"  FAIL {r.name} [{r.hash[:12]}]: {found}")


def report(runs: list[Run]) -> None:
    """Print what every run shares once, the energy checks, then per-run
    tables indexed by the varying parameters, then per-variant means with
    variants as columns. Energies in mJ."""
    vary = varying(runs)
    df = to_frame(runs)
    energy = [c for c in df.columns if c.endswith("_energy")]
    df[energy] *= 1e3
    df["board"] = df["board"].map(lambda b: "+".join(f"{f * 1e3:g}" for f in b))
    numeric = metric_columns(df)
    results = [*numeric, "presolve_plan", "plan", "board"]
    same = [c for c in results if df[c].nunique() == 1]
    shown = [c for c in results if c not in same]
    events = [c for c in shown if c.startswith("n_")]
    stats = [c for c in shown if c not in events]

    first = df.iloc[0]
    fixed = [p for p in PARAM_NAMES if p not in vary]
    print(f"{len(runs)} runs")
    print(_wrapped("fixed:", [f"{p}={_shown(first[p])}" for p in fixed]))
    print(_wrapped("varying:", vary or ["none"]))
    if same:
        print(
            _wrapped(
                "same in all:", [f"{_header(c)}={_result(first[c])}" for c in same]
            )
        )
    print_checks(runs)

    keys = [p for p in vary if p not in SOURCE_PARAMS]
    keys += [p for p in SOURCE_PARAMS if p in vary]
    keys = keys or ["name"]
    per_run = df.sort_values(keys)
    per_run.index = pd.MultiIndex.from_frame(per_run[keys].map(_shown))
    if stats:
        print("\nper run: energy (mJ), controller counters, plans that differ")
        print(_table(per_run[stats].rename(columns=_header)))
    if events:
        print("\nper run: event counts")
        print(_table(per_run[events].rename(columns=_header)))

    means = compare(runs)
    if len(means) < 2:
        return
    means[energy] *= 1e3
    means = means[["n", *(c for c in numeric if c in shown)]].T.rename(index=_header)
    means.columns = means.columns.map(
        lambda k: tuple(map(_shown, k)) if isinstance(k, tuple) else _shown(k)
    )
    print(f"\nmeans per variant, over {' and '.join(SOURCE_PARAMS)}")
    print(_table(means))


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare simulation result pickles.")
    ap.add_argument(
        "pattern",
        nargs="?",
        default="submission/**/*.pkl",
        help="recursive glob of pickles (default: %(default)s)",
    )
    ap.add_argument(
        "--plot",
        default="variants.png",
        help="where to save the variant comparison figure (default: %(default)s)",
    )
    ap.add_argument(
        "--baseline",
        default=",".join(f"{p}={v}" for p, v in BASELINE.items()),
        help="variant the plot shows changes from, as param=value pairs with "
        "values as the report prints them (default: %(default)s)",
    )
    args = ap.parse_args()
    baseline = dict(item.split("=", 1) for item in args.baseline.split(","))

    runs = load_runs(args.pattern)
    if not runs:
        raise SystemExit(f"no pickles match {args.pattern!r}")
    report(runs)
    if variant_params(runs):
        try:
            fig = plot_variants(runs, baseline)
        except ValueError as e:
            ap.error(str(e))
        fig.savefig(args.plot, dpi=150)
        print(f"\nsaved {args.plot}")


if __name__ == "__main__":
    main()
