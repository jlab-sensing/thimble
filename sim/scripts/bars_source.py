#!/usr/bin/env python

"""Bar-chart summary of one run_source.py experiment directory (template_<name>,
or a workload sweep such as sweep_cars), for one wake rule.

The bars are the final-state bars SimulationPlotter draws for runner.plot()
(models.py: _plot_final_energy, _plot_final_counts, _plot_final_transitions),
with one bar group per arm instead of per run, each the mean over the arm's
runs (held-out nodes x seeds; a sweep pools every workload cell):
  - energy: harvested (Source) next to Sinked + Remaining + Lost, stacked;
  - event counts per event name;
  - transitions: total events, completed cycles (report events), failed events.
Under each panel the same quantities as the change against LEACS (ratio of
means minus one), so the arms stay distinguishable when the absolute bars are
near-equal; paired wins/ties/losses on total events (same node, seed and
workload as the LEACS run) are printed there too. A sweep also gets a grid of
tasks/h per workload cell (a, b), every Thimble bar labelled with its change
against LEACS.
    python bars_source.py /home/mwmaster/catch/template_cars [--wake vmax] [--output DIR] [--rescan]
Default output: <outdir>/bars/, each figure as PDF and 300-dpi PNG. Per-run
numbers are cached in <output>/runs_<wake>.csv and reused while they cover the
same runs; --rescan rereads the pickles. Inputs are only read; loading and
colours come from report_source.py.
"""

import argparse
import os
import re
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

from report_source import KIND_COLORS, KIND_NAMES, STYLE, load_result, natural_key, plt, read_progress

# --- settings ---------------------------------------------------------------
ENERGY = {                                  # models.py _plot_final_energy
    "Source": dict(col="src_E", color="tab:blue", hatch=""),
    "Sinked": dict(col="sink_E", color="tab:orange", hatch=""),
    "Remaining": dict(col="cap_E", color="tab:green", hatch="//"),
    "Lost": dict(col="diff_E", color="tab:red", hatch=".."),
}
# Remaining and Lost are a few % of Source (Lost can be < 0: the caps start charged), so their
# ratios dwarf the rest; η on the absolute bars carries them.
ENERGY_REL = ["Source", "Sinked"]
ARM_HATCHES = ["", "//", "\\\\", "xx", "..", "++", "oo", "--"]
EVENT_ORDER = ["done:measure", "done:analyze", "done:tx", "done:rx", "report"]
TRANSITIONS = {"Total": "total", "Cycles\n(reports)": "n_report", "Failures": "failed"}
UP, DOWN = "#1B7837", "#B2182B"             # label colour of a gain / loss against LEACS
SNIFF_BYTES = 16384                         # the run name sits ~1 kB into each pickle
WORKERS = min(8, os.cpu_count() or 1)
DPI = 300


# --- loading ------------------------------------------------------------------
def sniff(path, names):
    """Run name from the pickle header without unpickling: the first
    SHORT_BINUNICODE string that is a progress record name, else None."""
    with open(path, "rb") as fh:
        head = fh.read(SNIFF_BYTES)
    for m in re.finditer(rb"\x8c(.)", head, re.S):
        s = head[m.end():m.end() + m.group(1)[0]].decode("utf-8", "replace")
        if s in names:
            return s
    return None


def run_row(path, wanted):
    """Final-state numbers of one run, or None if the pickle is not a wanted run."""
    res = load_result(path)
    rec = wanted.get(res.name)
    if rec is None:
        return None
    names = Counter(e.name for e in res.events)
    row = dict(name=res.name, kind=rec["kind"], node=rec["node"], seed=rec["seed"], a=rec.get("a"),
               b=rec.get("b"), plan=rec.get("plan"), duration=rec["duration"], tph_rec=rec["tasks_per_h"],
               src_E=float(res.src_energy), sink_E=float(res.sink_energy), cap_E=float(res.cap_energy),
               diff_E=float(res.diff_energy), total=len(res.events),
               failed=sum(bool(getattr(e, "failed", False)) for e in res.events))
    row.update({f"n_{n}": c for n, c in names.items()})
    return row


def scan(outdir, wanted, all_names):
    paths = sorted(os.path.join(outdir, "results", f)
                   for f in os.listdir(os.path.join(outdir, "results")) if f.endswith(".pkl"))
    todo, unknown = [], 0
    for p in paths:
        name = sniff(p, all_names)
        if name is None:
            unknown += 1
        if name is None or name in wanted:
            todo.append(p)
    print(f"  {len(paths)} pickles; loading {len(todo)} ({unknown} without a readable name) with {WORKERS} workers")
    rows = []
    with ProcessPoolExecutor(WORKERS) as pool:
        for i, row in enumerate(pool.map(partial(run_row, wanted=wanted), todo, chunksize=4)):
            if row is not None:
                rows.append(row)
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(todo)}")
    return pd.DataFrame(rows)


def load_runs(outdir, out, wake, rescan):
    recs, _, _ = read_progress(os.path.join(outdir, "progress.jsonl"))
    wanted = {r["name"]: r for r in recs if r.get("wake") == wake and r.get("phase") in ("eval", "sweep")}
    if not wanted:
        phases = sorted({(r.get("phase"), r.get("wake")) for r in recs}, key=str)
        raise SystemExit(f"{outdir}: no eval or sweep runs with wake rule '{wake}' in progress.jsonl "
                         f"(records have (phase, wake) {phases}); nothing to compare")
    os.makedirs(out, exist_ok=True)
    cache = os.path.join(out, f"runs_{wake}.csv")
    if not rescan and os.path.exists(cache):
        df = pd.read_csv(cache, dtype={"plan": str})
        if set(df.name) == set(wanted):
            print(f"  {len(df)} runs from {cache}")
            return df
    df = scan(outdir, wanted, {r["name"] for r in recs})
    missing = sorted(set(wanted) - set(df.name))
    if missing:
        raise SystemExit(f"{outdir}: {len(missing)} of {len(wanted)} runs have no pickle, e.g. {missing[:3]}")
    bad = df[~np.isclose(df.total * 3600 / df.duration, df.tph_rec)]
    if len(bad):
        print(f"  warning: {len(bad)} runs' event counts disagree with progress.jsonl tasks_per_h")
    if "n_report" not in df:
        df["n_report"] = 0
    ev_cols = [f"n_{n}" for n in EVENT_ORDER if f"n_{n}" in df] + sorted(
        c for c in df if c.startswith("n_") and c[2:] not in EVENT_ORDER)
    df[ev_cols] = df[ev_cols].fillna(0).astype(int)
    df = df[[c for c in df if not c.startswith("n_")] + ev_cols]
    df = df.sort_values(["a", "b", "kind", "node", "seed"]).reset_index(drop=True)
    df.to_csv(cache, index=False)
    print(f"  wrote {cache}")
    return df


# --- helpers ------------------------------------------------------------------
def arm_order(df):
    kinds = list(dict.fromkeys(df.kind))
    return ["leacs"] * ("leacs" in kinds) + [k for k in KIND_COLORS if k in kinds and k != "leacs"] + sorted(
        k for k in kinds if k not in KIND_COLORS)


def arm_color(kind, kinds):
    extra = [k for k in kinds if k not in KIND_COLORS]
    return KIND_COLORS.get(kind) or plt.get_cmap("Dark2")(extra.index(kind) % 8)


def arm_hatch(kind, kinds):
    return ARM_HATCHES[kinds.index(kind) % len(ARM_HATCHES)]


def arm_label(kind, plans=()):
    if kind == "leacs":
        return "LEACS" + (f" {plans[0]}" if len(plans) == 1 else "")
    return KIND_NAMES.get(kind, kind).replace("Thimble ", "Thimble\n")


def fmt_val(v):
    if not np.isfinite(v):
        return "n/a"
    a = abs(v)
    return f"{v:.0f}" if a >= 100 or v == int(v) else f"{v:.1f}" if a >= 10 else f"{v:.2f}" if a >= 0.1 else f"{v:.3f}"


def fmt_rel(r):
    if not np.isfinite(r):
        return "n/a"
    if r == 0:
        return "0%"
    a = abs(100 * r)
    nd = 2 if a < 1 else 1 if a < 10 else 0
    return f"{100 * r:+.{nd}f}%"


def rel(mean, base):
    """Ratio of means minus one; nan where LEACS's mean is 0."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(base > 0, mean / base - 1, np.nan)


def wtl(df, kind, col="total"):
    """Paired wins/ties/losses of kind against LEACS on the same cell."""
    key = ["a", "b", "node", "seed"]
    k = df[df.kind == kind].set_index(key)[col]
    b = df[df.kind == "leacs"].set_index(key)[col]
    d = (k - b).dropna()
    return int((d > 0).sum()), int((d == 0).sum()), int((d < 0).sum())


def _rel_axis(ax, values, title):
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    lo, hi = (min(0, finite.min()), max(0, finite.max())) if finite.size else (-0.01, 0.01)
    span = max(hi - lo, 1e-3)
    ax.set_ylim(lo - 0.3 * span * (lo < 0) - 0.05 * span, hi + 0.3 * span * (hi > 0) + 0.05 * span)
    ax.axhline(0, color="black", linewidth=0.9)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=None))
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("\u0394 vs LEACS (ratio of means)")
    ax.set_title(title)


def _rel_bars(ax, groups, rels, kinds, width, title):
    """rels: {kind: array over groups}; bars per Thimble arm, labelled with the change.
    A group where LEACS's mean is 0 has no ratio and gets one note instead."""
    others = [k for k in kinds if k != "leacs"]
    x = np.arange(len(groups))
    for i, k in enumerate(others):
        pos = x + (i - (len(others) - 1) / 2) * width
        bars = ax.bar(pos, np.nan_to_num(rels[k]), width, color=arm_color(k, kinds), hatch=arm_hatch(k, kinds),
                      edgecolor="black", linewidth=0.4)
        for rect, r in zip(bars, rels[k]):
            if np.isfinite(r):
                ax.annotate(fmt_rel(r), (rect.get_x() + rect.get_width() / 2, rect.get_height()),
                            xytext=(0, 2 if r >= 0 else -2), textcoords="offset points", ha="center",
                            va="bottom" if r >= 0 else "top", rotation=90, fontsize=6.5,
                            color=UP if r > 0 else DOWN if r < 0 else "black",
                            bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.4))
    ax.set_xticks(x, groups)
    _rel_axis(ax, np.concatenate([rels[k] for k in others]), title)
    lo, hi = ax.get_ylim()
    for xi in x:
        if not any(np.isfinite(rels[k][xi]) for k in others):
            ax.text(xi, (lo + hi) / 2, "n/a\n(LEACS 0)", ha="center", va="center", fontsize=6.5, color="0.35")


# --- figures ------------------------------------------------------------------
def panel_energy(ax, axr, df, kinds, labels):
    """Source next to stacked Sinked/Remaining/Lost per arm (_plot_final_energy)."""
    g = df.groupby("kind")[[e["col"] for e in ENERGY.values()]].mean().reindex(kinds)
    x, width, off = np.arange(len(kinds)), 0.36, 0.18
    src = ENERGY["Source"]
    ax.bar(x - off, g[src["col"]], width, color=src["color"], hatch=src["hatch"], label="Source",
           edgecolor="black", linewidth=0.6)
    bottom = np.zeros(len(kinds))
    for name in ["Sinked", "Remaining", "Lost"]:
        e = ENERGY[name]
        ax.bar(x + off, g[e["col"]], width, bottom=bottom, color=e["color"], hatch=e["hatch"], label=name,
               edgecolor="black", linewidth=0.6)
        bottom += g[e["col"]].to_numpy()
    for i, k in enumerate(kinds):
        s, sink = g.loc[k, "src_E"], g.loc[k, "sink_E"]
        ax.text(x[i] - off, s / 2, fmt_val(s), ha="center", va="center", fontsize=6.5, color="white")
        ax.text(x[i] + off, sink / 2, fmt_val(sink), ha="center", va="center", fontsize=6.5)
        ax.annotate(f"\u03b7 {sink / s:.0%}" if s else "\u03b7 n/a", (x[i] + off, bottom[i]), xytext=(0, 2),
                    textcoords="offset points", ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Energy per run (J)")
    ax.set_ylim(0, max(g[src["col"]].max(), bottom.max()) * 1.3)
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=2, loc="upper center", fontsize=6.5)
    ax.set_title("Energy (\u03b7 = Sinked / Source)")
    base = g.loc["leacs"]
    rels = {k: rel(g.loc[k, [ENERGY[n]["col"] for n in ENERGY_REL]].to_numpy(dtype=float),
                   base[[ENERGY[n]["col"] for n in ENERGY_REL]].to_numpy(dtype=float)) for k in kinds}
    _rel_bars(axr, ENERGY_REL, rels, kinds, 0.8 / max(1, len(kinds) - 1), "\u0394 energy vs LEACS")


def panel_grouped(ax, axr, df, kinds, cols, groups, title, ylabel, rel_title=None):
    """Grouped bars per arm over cols (_plot_final_counts / _plot_final_transitions),
    mean value on every bar."""
    mean = df.groupby("kind")[cols].mean().reindex(kinds)
    x, width = np.arange(len(cols)), 0.8 / len(kinds)
    for i, k in enumerate(kinds):
        pos = x + (i - (len(kinds) - 1) / 2) * width
        bars = ax.bar(pos, mean.loc[k], width, color=arm_color(k, kinds), hatch=arm_hatch(k, kinds),
                      edgecolor="black", linewidth=0.4)
        ax.bar_label(bars, [fmt_val(m) for m in mean.loc[k]], padding=2, rotation=90, fontsize=6.5)
    ax.set_xticks(x, groups)
    ax.set_ylim(0, max(1, mean.to_numpy().max()) * 1.25)
    ax.grid(axis="x", visible=False)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    base = mean.loc["leacs"].to_numpy(dtype=float)
    rels = {k: rel(mean.loc[k].to_numpy(dtype=float), base) for k in kinds}
    _rel_bars(axr, groups, rels, kinds, 0.8 / max(1, len(kinds) - 1), rel_title or f"\u0394 {title.lower()} vs LEACS")


def fig_summary(df, kinds, name, wake, out):
    plans = sorted({p for p in df[df.kind == "leacs"].plan.dropna()})
    labels = [arm_label(k, plans) for k in kinds]
    ev_cols = [c for c in df if c.startswith("n_")]
    ev_names = [c[2:].removeprefix("done:") for c in ev_cols]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), gridspec_kw=dict(height_ratios=[1.25, 1]))
    panel_energy(axes[0, 0], axes[1, 0], df, kinds, labels)
    panel_grouped(axes[0, 1], axes[1, 1], df, kinds, ev_cols, ev_names, "Event counts", "Events per run")
    w = ", ".join(f"{k.removeprefix('thimble_')} {'/'.join(map(str, wtl(df, k)))}" for k in kinds if k != "leacs")
    panel_grouped(axes[0, 2], axes[1, 2], df, kinds, list(TRANSITIONS.values()), list(TRANSITIONS),
                  "Transitions", "Events per run",
                  f"\u0394 transitions vs LEACS\npaired W/T/L on total events: {w}")
    handles = [Patch(facecolor=arm_color(k, kinds), hatch=arm_hatch(k, kinds), edgecolor="black", lw=0.4,
                     label=arm_label(k, plans).replace("\n", " ")) for k in kinds]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), bbox_to_anchor=(0.5, 0.965), frameon=False)
    n = df.groupby("kind").size().reindex(kinds)
    n_runs = f"{n.min()}" if n.min() == n.max() else f"{n.min()}\u2013{n.max()}"
    nodes = sorted(set(df.node), key=natural_key)
    seeds = ", ".join(map(str, sorted(set(df.seed))))
    cells = df[["a", "b"]].drop_duplicates().dropna()
    pooled = f", pooled over {len(cells)} workload cells (a, b)" if len(cells) > 1 else ""
    fig.suptitle(f"{name}, {wake} wake: mean per run over {n_runs} runs per arm "
                 f"({len(nodes)} held-out nodes \u00d7 seeds {seeds}{pooled})", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return _save(fig, out, f"bars_{name}_{wake}")


def fig_sweep_grid(df, kinds, name, wake, out):
    """tasks/h per arm in every (a, b) cell; Thimble bars labelled with the change vs LEACS."""
    df = df.assign(tph=df.total * 3600 / df.duration)
    a_vals, b_vals = sorted(df.a.unique()), sorted(df.b.unique())
    fig, axes = plt.subplots(len(a_vals), len(b_vals), figsize=(2.3 * len(b_vals), 1.9 * len(a_vals)),
                             squeeze=False, sharex=True)
    x = np.arange(len(kinds))
    letters = ["L" if k == "leacs" else k.removeprefix("thimble_")[0].upper() for k in kinds]
    plans = sorted(df[df.kind == "leacs"].plan.dropna().unique())
    for r, a in enumerate(a_vals):
        for c, b in enumerate(b_vals):
            ax = axes[r, c]
            mean = df[(df.a == a) & (df.b == b)].groupby("kind").tph.mean().reindex(kinds).to_numpy()
            bars = ax.bar(x, mean, 0.8, color=[arm_color(k, kinds) for k in kinds], edgecolor="black", linewidth=0.4)
            for rect, k in zip(bars, kinds):
                rect.set_hatch(arm_hatch(k, kinds))
            base = mean[kinds.index("leacs")]
            for xi, k in zip(x, kinds):
                if k == "leacs":
                    txt, color = fmt_val(base), "black"
                else:
                    rr = rel(np.array(mean[xi]), np.array(base)).item()
                    txt, color = fmt_rel(rr), UP if rr > 0 else DOWN if rr < 0 else "black"
                ax.annotate(txt, (xi, mean[xi]), xytext=(0, 2), textcoords="offset points", ha="center",
                            va="bottom", rotation=90, fontsize=6.5, color=color,
                            fontweight="bold" if k != "leacs" else "normal")
            ax.set_ylim(0, max(1, np.nanmax(mean)) * 1.6)
            ax.set_xticks(x, letters)
            ax.grid(axis="x", visible=False)
            plan = df[(df.a == a) & (df.b == b) & (df.kind == "leacs")].plan.dropna().unique()
            if len(plans) > 1 and len(plan) == 1:
                ax.text(0.02, 0.97, f"LEACS {plan[0]}", transform=ax.transAxes, ha="left", va="top", fontsize=6)
            if r == 0:
                ax.set_title(f"b = {b:g}")
            if c == 0:
                ax.set_ylabel(f"a = {a:g}\ntasks/h")
    handles = [Patch(facecolor=arm_color(k, kinds), hatch=arm_hatch(k, kinds), edgecolor="black", lw=0.4,
                     label=f"{c} = {arm_label(k, plans).replace(chr(10), ' ')}") for k, c in zip(kinds, letters)]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), bbox_to_anchor=(0.5, 0.965), frameon=False)
    runs = df.groupby(["a", "b", "kind"]).size()
    fig.suptitle(f"{name}, {wake} wake: tasks/h per workload, mean of {runs.min()} runs; LEACS bar labelled "
                 f"with its tasks/h, Thimble bars with the change of the mean vs LEACS\n"
                 f"a = P(analyze \u2192 measure), b = P(rx \u2192 tx)", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save(fig, out, f"bars_{name}_{wake}_grid")


def _save(fig, out, name):
    paths = [os.path.join(out, f"{name}.{ext}") for ext in ("pdf", "png")]
    for p in paths:
        fig.savefig(p, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return paths


# --- main ---------------------------------------------------------------------
def main(outdir, wake="vmax", output=None, rescan=False):
    start = time.time()
    outdir = os.path.abspath(outdir)
    name = os.path.basename(os.path.normpath(outdir)).removeprefix("template_")
    out = os.path.abspath(output or os.path.join(outdir, "bars"))
    print(f"[{name}] {wake} wake")
    df = load_runs(outdir, out, wake, rescan)
    kinds = arm_order(df)
    if "leacs" not in kinds:
        raise SystemExit(f"{outdir}: no LEACS runs with wake rule '{wake}' to compare against")
    plt.rcParams.update(STYLE)
    paths = fig_summary(df, kinds, name, wake, out)
    if df.a.notna().any() and df[["a", "b"]].drop_duplicates().shape[0] > 1:
        paths += fig_sweep_grid(df, kinds, name, wake, out)
    for p in paths:
        print(f"wrote {p}")
    print(f"runtime {time.time() - start:.0f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Bar-chart summary of one run_source.py experiment directory.")
    ap.add_argument("outdir", help="a template_<name> or sweep directory written by run_source.py")
    ap.add_argument("--wake", default="vmax", help="wake rule to summarize (default: vmax)")
    ap.add_argument("--output", default=None, help="output directory (default: <outdir>/bars)")
    ap.add_argument("--rescan", action="store_true", help="reread the pickles even if the run cache matches")
    args = ap.parse_args()
    main(args.outdir, args.wake, args.output, args.rescan)
