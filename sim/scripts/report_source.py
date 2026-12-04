#!/usr/bin/env python

"""PDF report for one run_source.py experiment directory (template_<name>).

Reads everything run_source.py left in the directory -- progress.jsonl,
summary.csv, ranking_<wake>.csv and results/<startup_hash>.pkl -- plus the
Bonito source file the runs used (its path is stored in the pickles), and
writes one PDF:
    python report_source.py /home/mwmaster/catch/template_cars [--output PATH]
Default output: <outdir>/<name>_report.pdf (template_cars -> cars_report.pdf).
The inputs are only read.

Every number in the text is computed from those files, so the script works on
any template_<name> directory. Figures are rendered with matplotlib into a
temporary directory; only the PDF persists. Needs reportlab besides the sim
package's own dependencies (numpy, pandas, matplotlib, h5py).

The pickles reference run_source.py's config classes as
__main__.LeacsPlanConfig and __main__.ThimbleConfig. load_result() replaces
every __main__ class with a plain attribute holder, so run_source.py is never
imported and nothing is simulated.
"""

import argparse
import datetime
import hashlib
import json
import math
import os
import pickle
import re
import sys
import tempfile
import time
import warnings
from collections import Counter
from itertools import combinations
from types import SimpleNamespace
from xml.sax.saxutils import escape

import h5py
import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
warnings.filterwarnings("ignore", message="Unable to import Axes3D")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import reportlab  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_CENTER, TA_RIGHT  # noqa: E402
from reportlab.lib.pagesizes import letter  # noqa: E402
from reportlab.lib.styles import ParagraphStyle  # noqa: E402
from reportlab.lib.units import inch  # noqa: E402
from reportlab.lib.utils import ImageReader  # noqa: E402
from reportlab.pdfbase.pdfmetrics import stringWidth  # noqa: E402
from reportlab.platypus import (  # noqa: E402
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# --- settings ---------------------------------------------------------------
STYLE = {                                   # scripts/figures.py, plus a grid
    "font.size": 8,
    "axes.labelsize": 8.5,
    "axes.titlesize": 8.5,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.4,
    "grid.linewidth": 0.4,
    "grid.alpha": 0.35,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "axes.grid": True,
}
KIND_COLORS = {"leacs": "#0072B2", "thimble_noreplan": "#E69F00",
               "thimble_depth": "#009E73", "thimble_risk": "#D55E00"}
EXTRA_COLORS = ["#CC79A7", "#56B4E9", "#F0E442", "0.4"]        # kinds not listed above
KIND_NAMES = {"thimble_noreplan": "Thimble no replan", "thimble_depth": "Thimble depth",
              "thimble_risk": "Thimble risk"}
TASK_COLORS = ["#FFE800", "#00D700", "#6EDFFF", "#E30000"]     # measure, analyze, tx, rx
LINE_STYLES = ["-", "--", "-.", ":"]        # per kind, so overlapping step lines stay visible
DEFAULT_SCALE = 64                          # BonitoSource.get_power (models.py)
IDLE_W = 1e-6                               # sink power above this is a running task
TRACE_POINTS = 20000                        # voltage samples kept per plotted run
SMOOTH_S = 60                               # moving mean of the source figure, seconds
FIG_DPI = 200
FIG_W = 7.0                                 # inches

PAGE_MARGIN = 0.75 * inch
FRAME_W = letter[0] - 2 * PAGE_MARGIN
FRAME_H = letter[1] - 2 * PAGE_MARGIN
HEAD_BG = colors.HexColor("#E6E6E6")
GRID_C = colors.HexColor("#999999")
CAPTION_C = colors.HexColor("#666666")


# --- loading ----------------------------------------------------------------
class _Stub:
    """Stand-in for a config class pickled from run_source.py's __main__."""

    def __setstate__(self, state):
        self.__dict__.update(state)


_STUBS = {}


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "__main__":
            return _STUBS.setdefault(name, type(name, (_Stub,), {}))
        return super().find_class(module, name)


def load_result(path):
    with open(path, "rb") as fh:
        return _Unpickler(fh).load()


def read_progress(path):
    """Records in file order, plus counts of lines read and lines that failed
    to parse (a line cut off by a crash). Read-only, unlike run_source."""
    recs, total, bad = [], 0, 0
    with open(path) as fh:
        for line in fh:
            if not line.strip():
                continue
            total += 1
            try:
                rec = json.loads(line)
                rec["name"]
                recs.append(rec)
            except (json.JSONDecodeError, KeyError, TypeError):
                bad += 1
    return recs, total, bad


def natural_key(name):
    """node2 before node10."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


def discover(outdir, recs):
    """Wakes, kinds, nodes, seeds, durations and LEACS plans, all from the records."""
    rank = [r for r in recs if r.get("phase") == "rank"]
    ev = [r for r in recs if r.get("phase") == "eval"]
    kinds = list(dict.fromkeys(r["kind"] for r in ev))
    if "leacs" in kinds:
        kinds = ["leacs"] + [k for k in kinds if k != "leacs"]
    plans = {}
    for r in ev:
        if r["kind"] == "leacs":
            plans.setdefault(r["wake"], r.get("plan"))
    return SimpleNamespace(
        outdir=outdir, name=os.path.basename(os.path.normpath(outdir)).removeprefix("template_"),
        wakes=list(dict.fromkeys(r["wake"] for r in recs)), kinds=kinds, plans=plans,
        has_rank=bool(rank),
        train_node=rank[0]["node"] if rank else None,
        test_nodes=sorted({r["node"] for r in ev}, key=natural_key),
        train_seeds=sorted({r["seed"] for r in rank}), test_seeds=sorted({r["seed"] for r in ev}),
        train_dur=rank[0]["duration"] if rank else None,
        eval_dur=ev[0]["duration"] if ev else None,
        file=(ev or rank)[0].get("file"),
    )


# --- one pass over the pickles -----------------------------------------------
def _flat(v):
    if isinstance(v, (list, tuple)):
        for x in v:
            yield from _flat(x)
    else:
        yield v


def trace_hash(ts, events):
    """First 16 hex digits of a SHA-256 over every trace array and the event log."""
    h = hashlib.sha256()
    for key in sorted(ts):
        for a in _flat(ts[key]):
            h.update(np.ascontiguousarray(a).tobytes())
    h.update(repr([(e.name, e.time) for e in events]).encode())
    return h.hexdigest()[:16]


def plan_string(z, K, N):
    """Each task's capacitor, as LEACS plan strings encode it (e.g. 3555)."""
    if z is None:
        return ""
    rows = np.asarray(z, dtype=float)[K:K + N * K].reshape(N, K)
    return "".join(str(int(i)) for i in rows.argmax(axis=1))


def replan_attempts(cfg):
    """Replans the controller tried (callback.py): the depth trigger fires at
    every nonzero multiple of replan_depth; the forecast trigger whenever a
    check triggers and is not gated."""
    if cfg.replan_trigger == "depth" and cfg.replan_depth > 0:
        return cfg.depth // cfg.replan_depth
    if cfg.replan_trigger == "forecast":
        return cfg.forecast_triggers - cfg.forecast_gated
    return 0


def task_list(cfg):
    a = cfg.assigner
    return sorted(a.tasks, key=lambda t: a.task_idx[t.name])


def run_row(path, res, rec, train_dur):
    """One row of the per-run table."""
    cfg, ts, events = res.config, res.ts, res.events
    t = np.asarray(ts["time"])
    duration = rec["duration"]
    tasks = task_list(cfg)
    a = cfg.assigner
    names = Counter(e.name for e in events)
    n_tasks = len(events)
    n_reports = names.get("report", 0)

    w = np.diff(t)
    p = np.asarray(ts["pwr_sink"])[:-1]
    matched = np.zeros(len(p), dtype=bool)
    busy = {}
    for task in tasks:
        m = np.isclose(p, task.cost, rtol=1e-6, atol=0)
        busy[task.name] = float(w[m].sum())
        matched |= m
    load_E = sum(task.cost * busy[task.name] for task in tasks)
    board = np.flatnonzero(a.board)
    caps = ts["capacitors"]

    attempts = replan_attempts(cfg)
    row = dict(
        file=os.path.basename(path), stem=os.path.splitext(os.path.basename(path))[0],
        size=os.path.getsize(path), mtime=os.path.getmtime(path), name=res.name,
        hash_ok=os.path.splitext(os.path.basename(path))[0] == cfg.startup_hash,
        phase=rec["phase"], wake=rec["wake"], kind=rec["kind"], node=rec["node"], seed=rec["seed"],
        plan=rec.get("plan"), duration=duration,
        tph_rec=rec.get("tasks_per_h", np.nan), rph_rec=rec.get("reports_per_h", np.nan),
        samples=len(t), t_end=float(t[-1]), dt_med=float(np.median(w)),
        tasks=n_tasks, reports=n_reports,
        tph=n_tasks * 3600 / duration, rph=n_reports * 3600 / duration,
        tph_first=(sum(e.time <= train_dur for e in events) * 3600 / train_dur
                   if rec["phase"] == "eval" and train_dur else np.nan),
        n_failed=sum(bool(getattr(e, "failed", False)) for e in events),
        n_ignore=sum(bool(getattr(e, "ignore", False)) for e in events),
        src_E=float(res.src_energy), sink_E=float(res.sink_energy),
        cap_E=float(res.cap_energy), diff_E=float(res.diff_energy),
        load_E=load_E, busy=sum(busy.values()),
        other_busy=float(w[(p > IDLE_W) & ~matched].sum()),
        board_idx=tuple(int(j) for j in board),
        board="+".join(f"{res.farads[j] * 1e3:g}" for j in board),
        plan_final=plan_string(cfg.assignment, a.K, a.N),
        plan_presolve=plan_string(getattr(cfg, "presolve_assignment", None), a.K, a.N),
        v_final=tuple(float(np.asarray(c)[-1]) for c in caps),
        v_peak=tuple(float(np.max(c)) for c in caps),
        depth=cfg.depth, full_lap=cfg.full_lap, forecast_checks=cfg.forecast_checks,
        forecast_triggers=cfg.forecast_triggers, forecast_gated=cfg.forecast_gated,
        fallbacks=cfg.replan_fallbacks, attempts=attempts, successful=attempts - cfg.replan_fallbacks,
        replan_trigger=cfg.replan_trigger, trace_hash=trace_hash(ts, events),
    )
    row["eff"] = row["sink_E"] / row["src_E"] if row["src_E"] else np.nan
    row["E_task"] = load_E / n_tasks if n_tasks else np.nan
    for name in ["done:measure", "done:analyze", "done:tx", "done:rx", "report"]:
        row[f"n_{name.split(':')[-1]}"] = names.get(name, 0)
    for task in tasks:
        row[f"busy_{task.name}"] = busy[task.name]
    return row


def settings_of(res):
    cfg = res.config
    cap = res.caps[0]
    return dict(
        farads=list(res.farads), v_min=cap.v_min, v_max=cap.v_max, v_init=cap.initial_voltage,
        cap_limit=cfg.cap_limit, p_lines=res.p_lines, routing=cfg.harvest_routing,
        a=cfg.sm.a, b=cfg.sm.b, wake_margin=cfg.wake_margin, charge_band=cfg.charge_band,
        dt=cfg.src.dt, downsample=cfg.src.downsample, fullpath=os.path.normpath(cfg.src.fullpath),
        tasks=task_list(cfg), transitions=cfg.sm.transitions, task_idx=cfg.assigner.task_idx,
    )


ARM_FIELDS = ["replan_trigger", "replan_depth", "qp_weighting", "certificate", "freeze_board",
              "cover_board", "replan_fallback", "forecast_gate", "forecast_horizon",
              "forecast_risk", "visit_rule", "visit_depth"]


def arm_of(cfg):
    a = cfg.assigner
    out = {}
    for f in ARM_FIELDS:
        out[f] = getattr(cfg, f, getattr(a, f, None))
    return out


def scan_results(site, by_name):
    """Every results/*.pkl, one at a time. Returns the per-run table, the
    eval runs' event logs, the plotted traces and the source-scale samples,
    plus files with no progress record."""
    rows, extras, orphans = [], {}, []
    settings, arms = None, {}
    sel_node = site.test_nodes[0] if site.test_nodes else None
    sel_seed = site.test_seeds[0] if site.test_seeds else None
    paths = sorted(os.path.join(site.outdir, "results", f)
                   for f in os.listdir(os.path.join(site.outdir, "results")) if f.endswith(".pkl"))
    for i, path in enumerate(paths):
        res = load_result(path)
        rec = by_name.get(res.name)
        if rec is None:
            orphans.append((os.path.basename(path), res.name))
            continue
        rows.append(run_row(path, res, rec, site.train_dur))
        if rec["phase"] == "eval":
            if settings is None:
                settings = settings_of(res)
            arms.setdefault(rec["kind"], arm_of(res.config))
            ex = dict(events=[(e.name, float(e.time)) for e in res.events])
            ts = res.ts
            if rec["node"] == sel_node and rec["seed"] == sel_seed:
                t = np.asarray(ts["time"])
                sl = slice(None, None, max(1, len(t) // TRACE_POINTS))
                board = np.flatnonzero(res.config.assigner.board)
                ex["trace"] = dict(
                    time=t[sl], v_sink=np.asarray(ts["v_sink"])[sl],
                    caps={int(j): np.asarray(ts["capacitors"][j])[sl] for j in board},
                    farads=list(res.farads), v_min=res.caps[0].v_min, v_max=res.caps[0].v_max)
            if rec["kind"] == "leacs" and rec["seed"] == sel_seed:
                ex["src"] = (np.asarray(ts["time"]).copy(), np.asarray(ts["pwr_src"]).copy())
            extras[res.name] = ex
        del res
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(paths)} pickles")
    return pd.DataFrame(rows), extras, orphans, settings, arms, len(paths)


# --- source traces -------------------------------------------------------------
def read_source(site, settings, extras, df):
    """Every node of the source file over the eval window, the measured scale
    of the stored samples to simulated power, and per-node statistics."""
    dt, ds = settings["dt"], settings["downsample"]
    n = int(round(site.eval_dur / dt))
    out = SimpleNamespace(ok=False, error="", nodes=[], raw={}, scale=float(DEFAULT_SCALE),
                          measured=np.nan, match=np.nan, at_k=np.nan, at_k1=np.nan, n_samples=0, table=[],
                          smooth={}, path=settings["fullpath"])
    try:
        with h5py.File(settings["fullpath"], "r") as f:
            out.nodes = sorted(f["data"].keys(), key=natural_key)
            stored_t = np.asarray(f["time"][0:(n + 2) * ds:ds], dtype=float)
            for node in out.nodes:            # one sample past the window, for lookups at k + 1
                print(f"  source {node}")
                out.raw[node] = np.asarray(f["data"][node][0:(n + 2) * ds:ds], dtype=float)
    except (OSError, KeyError) as e:
        out.error = f"{type(e).__name__}: {e}"
        return out
    out.ok = True

    # BonitoSource.get_power(t) returns scale x the first stored sample at or
    # after t (index k). A recorded step's power is the sample at k or k + 1.
    r0, r1 = [], []
    ev = df[(df.phase == "eval") & (df.kind == "leacs") & (df.seed == site.test_seeds[0])]
    for name, node in zip(ev.name, ev.node):
        if "src" not in extras.get(name, {}) or node not in out.raw:
            continue
        t, ps = extras[name]["src"]
        x = out.raw[node]
        m = ps > 1e-8
        k = np.minimum(np.searchsorted(stored_t, t[m], side="left"), len(x) - 2)
        x0, x1, pr = x[k], x[k + 1], ps[m]
        ok = (np.abs(x0) > 1e-7) & (np.abs(x1) > 1e-7)
        r0.append(pr[ok] / x0[ok])
        r1.append(pr[ok] / x1[ok])
    if r0:
        r0, r1 = np.concatenate(r0), np.concatenate(r1)
        out.n_samples = len(r0)
        if len(r0):
            values, n_each = np.unique(np.round(np.r_[r0, r1], 6), return_counts=True)
            out.measured = float(values[n_each.argmax()])
            at_k = np.isclose(r0, out.measured, rtol=1e-6)
            at_k1 = np.isclose(r1, out.measured, rtol=1e-6) & ~at_k
            out.at_k, out.at_k1 = float(at_k.mean()), float(at_k1.mean())
            out.match = out.at_k + out.at_k1
            if out.match >= 0.9:
                out.scale = out.measured

    win = int(round(SMOOTH_S / dt))
    n_train = int(round(site.train_dur / dt)) if site.train_dur else None
    for node in out.nodes:
        x = out.raw[node][1:n + 1] * out.scale      # the samples get_power returns over (0, eval_dur]
        role = "train" if node == site.train_node else "test" if node in site.test_nodes else "unused"
        out.table.append(dict(
            node=node, role=role,
            mean_train_mW=float(x[:n_train].mean() * 1e3) if n_train else np.nan,
            mean_eval_mW=float(x.mean() * 1e3),
            energy_J=float(x.sum() * dt),
            frac_neg=float(np.mean(x < 0)),
        ))
        out.smooth[node] = np.convolve(x, np.ones(win) / win, mode="valid")
    out.table = pd.DataFrame(out.table).set_index("node")
    return out


# --- aggregates ----------------------------------------------------------------
def paired(ev, wake, kind, base="leacs"):
    """Cells (node, seed) with both runs: kind's and base's tasks/h."""
    a = ev[(ev.wake == wake) & (ev.kind == kind)].set_index(["node", "seed"]).tph
    b = ev[(ev.wake == wake) & (ev.kind == base)].set_index(["node", "seed"]).tph
    return pd.concat([a.rename("x"), b.rename("y")], axis=1, join="inner")


def summarize(site, ev):
    """run_source.summarize, plus factor, median ratio, W/T/L and excluded cells."""
    out = []
    for wake in site.wakes:
        for kind in site.kinds:
            rs = ev[(ev.wake == wake) & (ev.kind == kind)]
            row = dict(wake=wake, arm=kind, runs=len(rs), tasks_per_h=rs.tph.mean(),
                       reports_per_h=rs.rph.mean(), vs_leacs=np.nan, wins=np.nan, factor=np.nan,
                       median_ratio=np.nan, wtl="", excluded=0, cells=0)
            if kind != "leacs":
                j = paired(ev, wake, kind)
                nz = j[(j.x != 0) & (j.y != 0)]
                ratios = np.log(nz.x / nz.y)
                if len(ratios):
                    row.update(vs_leacs=ratios.mean(), wins=np.mean(ratios > 0),
                               factor=math.exp(ratios.mean()), median_ratio=float(np.median(ratios)))
                row.update(wtl=f"{int((j.x > j.y).sum())}/{int((j.x == j.y).sum())}/{int((j.x < j.y).sum())}",
                           excluded=len(j) - len(nz), cells=len(j))
            out.append(row)
    return pd.DataFrame(out)


def compare_summary(ours, path):
    """Each reproduced value against summary.csv. Returns (ok, detail)."""
    if not os.path.exists(path):
        return False, "summary.csv missing"
    theirs = pd.read_csv(path)
    bad = []
    keys_ours = set(zip(ours.wake, ours.arm))
    keys_theirs = set(zip(theirs.wake, theirs.arm))
    if keys_ours != keys_theirs:
        bad.append(f"rows differ: {sorted(keys_ours ^ keys_theirs)}")
    t = theirs.set_index(["wake", "arm"])
    for _, r in ours.iterrows():
        if (r.wake, r.arm) not in t.index:
            continue
        s = t.loc[(r.wake, r.arm)]
        for col in ["runs", "tasks_per_h", "vs_leacs", "wins"]:
            a, b = float(r[col]), float(s[col])
            if not ((np.isnan(a) and np.isnan(b)) or abs(a - b) <= 1e-9):
                bad.append(f"{r.wake}/{r.arm} {col}: {a:.6g} vs {b:.6g}")
    return not bad, "; ".join(bad) if bad else f"{len(ours)} rows x 4 columns equal within 1e-9"


def identity(site, ev):
    """Kind pairs with identical traces per wake, and seeds sharing a trace."""
    pairs = []
    for wake in site.wakes:
        for k1, k2 in combinations(site.kinds, 2):
            h1 = ev[(ev.wake == wake) & (ev.kind == k1)].set_index(["node", "seed"]).trace_hash
            h2 = ev[(ev.wake == wake) & (ev.kind == k2)].set_index(["node", "seed"]).trace_hash
            j = pd.concat([h1.rename("a"), h2.rename("b")], axis=1, join="inner")
            pairs.append(dict(wake=wake, a=k1, b=k2, equal=int((j.a == j.b).sum()), cells=len(j)))
    groups = []
    for (wake, kind, node), g in ev.groupby(["wake", "kind", "node"], sort=False):
        for h, gg in g.groupby("trace_hash"):
            if len(gg) > 1:
                seeds = sorted(gg.seed)
                text = f"all {len(seeds)} seeds" if len(seeds) == len(g) else " = ".join(f"seed{s}" for s in seeds)
                groups.append(dict(wake=wake, kind=kind, node=node, seeds=seeds, text=text))
    return pd.DataFrame(pairs), pd.DataFrame(groups, columns=["wake", "kind", "node", "seeds", "text"])


def read_rankings(site, df):
    """ranking_<wake>.csv per wake, and its checks against the rank pickles."""
    out, checks = {}, []
    rank = df[df.phase == "rank"]
    for wake in site.wakes:
        path = os.path.join(site.outdir, f"ranking_{wake}.csv")
        if not os.path.exists(path):
            continue
        rk = pd.read_csv(path, dtype={"plan": str})
        out[wake] = rk
        means = rank[rank.wake == wake].groupby("plan").tph.mean()
        csv_means = rk.set_index("plan").tasks_per_h
        common = means.index.intersection(csv_means.index)
        diff = (means[common] - csv_means[common]).abs().max() if len(common) else np.nan
        checks.append(dict(wake=wake, n_csv=len(rk), n_pkl=len(means), common=len(common),
                           max_diff=float(diff), top=rk.plan.iloc[0], eval_plan=site.plans.get(wake)))
    return out, pd.DataFrame(checks)


# --- formatting ------------------------------------------------------------------
def fmt(x, nd=2, unit=""):
    if x is None:
        return "n/a"
    try:
        if not np.isfinite(x):
            return "n/a"
    except TypeError:
        return str(x)
    return f"{x:.{nd}f}{unit}"


def fmt_pct(x, nd=0):
    return "n/a" if x is None or not np.isfinite(x) else f"{100 * x:.{nd}f} %"


def counts(values):
    """'3232 x13, 3322 x2' (most common first)."""
    return ", ".join(f"{v or 'n/a'} \u00d7{n}" for v, n in Counter(values).most_common())


def kind_label(site, kind, wake=None):
    if kind == "leacs":
        return f"LEACS {site.plans[wake]}" if wake in site.plans else "LEACS"
    return KIND_NAMES.get(kind, kind)


def kind_short(kind):
    return "LEACS" if kind == "leacs" else kind.removeprefix("thimble_")


def kind_color(site, kind):
    if kind in KIND_COLORS:
        return KIND_COLORS[kind]
    unknown = [k for k in site.kinds if k not in KIND_COLORS]
    return EXTRA_COLORS[unknown.index(kind) % len(EXTRA_COLORS)]


def node_color(ctx, node):
    return plt.get_cmap("tab10")(ctx.all_nodes.index(node) % 10)


def seeds_text(seeds):
    return ", ".join(str(s) for s in seeds)


# --- figures -----------------------------------------------------------------------
def _save(fig, tmp, name):
    path = os.path.join(tmp, f"{name}.png")
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def _bars_minmax(ax, x, mean, lo, hi, width, color, label=None, **kw):
    ax.bar(x, mean, width, color=color, label=label, edgecolor="black", linewidth=0.3, **kw)
    ax.errorbar(x, mean, yerr=[np.asarray(mean) - lo, np.asarray(hi) - mean], fmt="none",
                ecolor="black", elinewidth=0.6, capsize=1.5)


def fig_source(ctx, tmp):
    src, site = ctx.source, ctx.site
    dt = ctx.settings["dt"]
    fig, axes = plt.subplots(len(src.nodes), 1, figsize=(FIG_W, 0.95 * len(src.nodes) + 0.5), sharex=True)
    axes = np.atleast_1d(axes)
    win = int(round(SMOOTH_S / dt))
    for ax, node in zip(axes, src.nodes):
        y = src.smooth[node] * 1e3
        tmin = (np.arange(len(y)) + (win + 1) / 2) * dt / 60      # x[i] is the sample at (i + 1) dt
        color = "black" if node == site.train_node else node_color(ctx, node)
        ax.plot(tmin, y, color=color, lw=0.8)
        if site.train_dur:
            ax.axvspan(0, site.train_dur / 60, color="0.88", zorder=0, lw=0)
        role = src.table.loc[node, "role"]
        ax.set_ylabel(f"{node}\n({role})", rotation=0, ha="right", va="center", fontsize=7.5)
        ax.text(1.01, 0.5, f"{src.table.loc[node, 'mean_eval_mW']:.2f} mW", transform=ax.transAxes,
                va="center", fontsize=7)
        ax.set_ylim(bottom=min(0, y.min()))
    axes[-1].set_xlabel("time (min)")
    axes[-1].set_xlim(0, site.eval_dur / 60)
    fig.text(0.0, 0.5, "source power (mW)", rotation=90, va="center", ha="right", fontsize=8)
    return _save(fig, tmp, "fig_source")


def fig_ranking(ctx, tmp):
    site = ctx.site
    wakes = [w for w in site.wakes if w in ctx.rankings]
    fig, axes = plt.subplots(1, len(wakes), figsize=(FIG_W, 2.8), squeeze=False)
    ncap_colors = {}
    pal = ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]
    for ax, wake in zip(axes[0], wakes):
        rk = ctx.rankings[wake]
        seeds = rk[[c for c in rk.columns if c.startswith("seed")]].to_numpy(float)
        x = np.arange(1, len(rk) + 1)
        for nc in sorted(rk.n_caps.unique()):
            ncap_colors.setdefault(nc, pal[len(ncap_colors) % len(pal)])
            m = (rk.n_caps == nc).to_numpy()
            ax.vlines(x[m], seeds.min(1)[m], seeds.max(1)[m], color=ncap_colors[nc], lw=0.6, alpha=0.6)
            ax.scatter(x[m], rk.tasks_per_h[m], s=6, color=ncap_colors[nc],
                       label=f"{nc} capacitor{'s' if nc > 1 else ''}", zorder=3)
        chosen = site.plans.get(wake)
        if chosen in set(rk.plan):
            i = int(np.flatnonzero(rk.plan.to_numpy() == chosen)[0])
            ax.scatter([x[i]], [rk.tasks_per_h.iloc[i]], marker="*", s=90, color="red", zorder=4,
                       label="chosen plan")
            ax.annotate(f"{chosen}: {rk.tasks_per_h.iloc[i]:.1f}", (x[i], rk.tasks_per_h.iloc[i]),
                        xytext=(12, -4), textcoords="offset points", fontsize=7, color="red")
        ax.set_title(f"{wake} wake")
        ax.set_xlabel("rank")
        ax.legend(loc="lower left", fontsize=6.5)
    axes[0][0].set_ylabel(f"tasks/h on {site.train_node}")
    fig.tight_layout()
    return _save(fig, tmp, "fig_ranking")


def train_test_table(ctx):
    """Chosen LEACS plan's tasks/h over the first train-duration seconds, per node and seed."""
    site, df = ctx.site, ctx.df
    rows = []
    for wake in site.wakes:
        plan = site.plans.get(wake)
        tr = df[(df.phase == "rank") & (df.wake == wake) & (df.plan == plan)]
        for _, r in tr.sort_values("seed").iterrows():
            rows.append(dict(wake=wake, node=site.train_node, role="train", seed=r.seed, tph=r.tph))
        te = df[(df.phase == "eval") & (df.wake == wake) & (df.kind == "leacs")]
        for _, r in te.iterrows():
            rows.append(dict(wake=wake, node=r.node, role="test", seed=r.seed, tph=r.tph_first))
    return pd.DataFrame(rows)


def fig_train_test(ctx, tmp):
    site, tt = ctx.site, ctx.train_test
    fig, axes = plt.subplots(1, len(site.wakes), figsize=(FIG_W, 2.6), squeeze=False)
    for ax, wake in zip(axes[0], site.wakes):
        g = tt[tt.wake == wake].groupby("node", sort=False).tph.agg(["mean", "min", "max"])
        nodes = [site.train_node] + site.test_nodes
        g = g.reindex(nodes)
        x = np.arange(len(nodes))
        cols = ["black" if n == site.train_node else node_color(ctx, n) for n in nodes]
        _bars_minmax(ax, x, g["mean"].to_numpy(), g["min"].to_numpy(), g["max"].to_numpy(), 0.65, cols)
        for xi, v, hi in zip(x, g["mean"], g["max"]):
            ax.text(xi + 0.05, hi, f"{v:.0f}", ha="left", va="bottom", fontsize=6.5)
        ax.set_xticks(x, [f"{n}\n(train)" if n == site.train_node else n for n in nodes])
        ax.set_title(f"{wake} wake, LEACS {site.plans.get(wake)}")
        ax.set_ylim(0, max(1, np.nanmax(g["max"])) * 1.15)
    axes[0][0].set_ylabel(f"tasks/h, first {site.train_dur} s")
    fig.tight_layout()
    return _save(fig, tmp, "fig_train_test")


def fig_headline(ctx, tmp):
    site, ev = ctx.site, ctx.ev
    fig, axes = plt.subplots(len(site.wakes), 1, figsize=(FIG_W, 2.5 * len(site.wakes)), squeeze=False)
    groups = site.test_nodes + ["all"]
    k = len(site.kinds)
    width = 0.8 / k
    for ax, wake in zip(axes[:, 0], site.wakes):
        top = 0
        for i, kind in enumerate(site.kinds):
            rs = ev[(ev.wake == wake) & (ev.kind == kind)]
            g = rs.groupby("node").tph.agg(["mean", "min", "max"]).reindex(site.test_nodes)
            mean = np.r_[g["mean"], rs.tph.mean()]
            lo, hi = np.r_[g["min"], rs.tph.min()], np.r_[g["max"], rs.tph.max()]
            x = np.arange(len(groups)) - 0.4 + width * (i + 0.5)
            _bars_minmax(ax, x, mean, lo, hi, width, kind_color(site, kind), kind_label(site, kind, wake))
            top = max(top, np.nanmax(hi))
        ax.set_xticks(np.arange(len(groups)), groups)
        ax.axvline(len(groups) - 1.5, color="0.5", lw=0.6)
        ax.set_ylim(0, max(1, top) * 1.3)
        ax.set_ylabel("tasks/h")
        ax.set_title(f"{wake} wake")
        ax.legend(loc="upper left", ncol=k, fontsize=6.5)
    fig.tight_layout()
    return _save(fig, tmp, "fig_headline")


def fig_paired(ctx, tmp):
    site, ev = ctx.site, ctx.ev
    others = [k for k in site.kinds if k != "leacs"]
    fig, axes = plt.subplots(1, len(site.wakes), figsize=(FIG_W, 3.0), squeeze=False)
    rng = np.random.default_rng(0)
    for ax, wake in zip(axes[0], site.wakes):
        cells = {kind: paired(ev, wake, kind) for kind in others}
        finite = np.concatenate([np.log(j.x[(j.x > 0) & (j.y > 0)] / j.y[(j.x > 0) & (j.y > 0)])
                                 for j in cells.values()] + [np.zeros(1)])
        lo, hi = finite.min(), finite.max()
        pad = max(0.3, 0.12 * (hi - lo))
        ylo, yhi = lo - pad, hi + pad
        labels = []
        for i, kind in enumerate(others):
            j = cells[kind].reset_index()
            for _, r in j.iterrows():
                xj = i + rng.uniform(-0.18, 0.18)
                c = node_color(ctx, r.node)
                if r.x > 0 and r.y > 0:
                    ax.scatter(xj, np.log(r.x / r.y), s=14, color=c, zorder=3)
                else:
                    y = ylo + 0.04 * (yhi - ylo) if r.y > 0 else yhi - 0.04 * (yhi - ylo) if r.x > 0 else 0
                    ax.scatter(xj, y, s=16, facecolor="none", edgecolor=c, lw=0.9, zorder=3)
            s = ctx.summary[(ctx.summary.wake == wake) & (ctx.summary.arm == kind)].iloc[0]
            if np.isfinite(s.vs_leacs):
                ax.hlines(s.vs_leacs, i - 0.3, i + 0.3, color="black", lw=1.2, zorder=4)
            labels.append(f"{kind_short(kind)}\nW/T/L {s.wtl}\n{s.excluded} excluded")
        ax.axhline(0, color="0.3", lw=0.7)
        ax.set_ylim(ylo, yhi)
        ax.set_xticks(range(len(others)), labels)
        ax.set_xlim(-0.6, len(others) - 0.4)
        ax.set_title(f"{wake} wake vs LEACS {site.plans.get(wake)}")
    axes[0][0].set_ylabel("log(tasks/h Thimble / LEACS)")
    handles = [Line2D([], [], marker="o", ls="", color=node_color(ctx, n), label=n) for n in site.test_nodes]
    handles.append(Line2D([], [], marker="o", ls="", markerfacecolor="none", markeredgecolor="0.3",
                          label="zero-task cell"))
    handles.append(Line2D([], [], color="black", lw=1.2, label="mean (vs_leacs)"))
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), fontsize=6.5,
               bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    return _save(fig, tmp, "fig_paired")


def fig_cumulative(ctx, tmp, wake):
    site, ev = ctx.site, ctx.ev
    seed = site.test_seeds[0]
    nodes = site.test_nodes
    ncol = 3
    nrow = math.ceil(len(nodes) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(FIG_W, 2.0 * nrow + 0.3), squeeze=False, sharex=True)
    dur = site.eval_dur
    for ax, node in zip(axes.flat, nodes):
        for kind in site.kinds:
            r = ev[(ev.wake == wake) & (ev.kind == kind) & (ev.node == node) & (ev.seed == seed)]
            if r.empty:
                continue
            times = np.sort([t for _, t in ctx.extras[r.name.iloc[0]]["events"]])
            n = len(times)
            ax.step(np.r_[0, times, dur] / 3600, np.r_[0, np.arange(1, n + 1), n], where="post",
                    color=kind_color(site, kind), lw=1.0, ls=LINE_STYLES[site.kinds.index(kind) % len(LINE_STYLES)],
                    label=kind_label(site, kind, wake))
        ax.set_title(f"{node}, seed {seed}")
        ax.set_xlim(0, dur / 3600)
    for ax in axes.flat[len(nodes):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("completed tasks")
    for ax in axes[-1]:
        ax.set_xlabel("time (h)")
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(l), fontsize=7, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    return _save(fig, tmp, f"fig_cumulative_{wake}")


def fig_energy(ctx, tmp):
    site, ev = ctx.site, ctx.ev
    fig, axes = plt.subplots(2, len(site.wakes), figsize=(FIG_W, 4.6), squeeze=False)
    k = len(site.kinds)
    width = 0.8 / k
    for c, wake in enumerate(site.wakes):
        for i, kind in enumerate(site.kinds):
            g = ev[(ev.wake == wake) & (ev.kind == kind)].groupby("node")[["load_E", "eff"]].mean()
            g = g.reindex(site.test_nodes)
            x = np.arange(len(site.test_nodes)) - 0.4 + width * (i + 0.5)
            kw = dict(color=kind_color(site, kind), edgecolor="black", linewidth=0.3)
            axes[0, c].bar(x, g.load_E, width, label=kind_label(site, kind), **kw)
            axes[1, c].bar(x, 100 * g.eff, width, **kw)
        for r in range(2):
            axes[r, c].set_xticks(range(len(site.test_nodes)), site.test_nodes)
        axes[0, c].set_title(f"{wake} wake")
    axes[0, 0].set_ylabel("load energy (J)")
    axes[1, 0].set_ylabel("sink / source energy (%)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(l), fontsize=7, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    return _save(fig, tmp, "fig_energy")


def fig_busy(ctx, tmp):
    site, ev = ctx.site, ctx.ev
    tasks = [t.name for t in ctx.settings["tasks"]]
    fig, axes = plt.subplots(len(site.wakes), 1, figsize=(FIG_W, 2.9 * len(site.wakes)), squeeze=False)
    for ax, wake in zip(axes[:, 0], site.wakes):
        g = ev[ev.wake == wake].groupby(["node", "kind"])[[f"busy_{t}" for t in tasks]].mean()
        x, labels, pos = [], [], 0.0
        order = []
        for node in site.test_nodes:
            for kind in site.kinds:
                order.append((node, kind))
                x.append(pos)
                labels.append(f"{node}/{kind_short(kind)}")
                pos += 1
            pos += 0.6
        bottom = np.zeros(len(order))
        for ti, t in enumerate(tasks):
            vals = np.array([g.loc[o, f"busy_{t}"] if o in g.index else 0 for o in order])
            ax.bar(x, vals, 0.8, bottom=bottom, color=TASK_COLORS[ti % len(TASK_COLORS)],
                   edgecolor="black", linewidth=0.3, label=t)
            bottom += vals
        ax.set_xticks(x, labels, rotation=45, ha="right", fontsize=6.5)
        ax.set_ylabel("busy time (s)")
        ax.set_title(f"{wake} wake")
        ax.legend(loc="upper left", ncol=len(tasks), fontsize=6.5)
        ax.set_ylim(0, max(1, bottom.max()) * 1.2)
    fig.tight_layout()
    return _save(fig, tmp, "fig_busy")


def fig_caps(ctx, tmp, wake):
    site, ev = ctx.site, ctx.ev
    node, seed = site.test_nodes[0], site.test_seeds[0]
    kinds = site.kinds
    ncol = 2
    nrow = math.ceil(len(kinds) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(FIG_W, 2.3 * nrow + 0.2), squeeze=False,
                             sharex=True, sharey=True)
    styles = ["-", "--", "-.", ":"]
    for ax, kind in zip(axes.flat, kinds):
        r = ev[(ev.wake == wake) & (ev.kind == kind) & (ev.node == node) & (ev.seed == seed)]
        if r.empty or "trace" not in ctx.extras[r.name.iloc[0]]:
            ax.set_visible(False)
            continue
        tr = ctx.extras[r.name.iloc[0]]["trace"]
        th = tr["time"] / 3600
        ax.plot(th, tr["v_sink"], color="0.6", lw=0.5, label="v_sink")
        for i, (j, v) in enumerate(tr["caps"].items()):
            ax.plot(th, v, lw=0.9, ls=styles[i % len(styles)], color=["#0072B2", "#D55E00", "#009E73"][i % 3],
                    label=f"cap{j} {tr['farads'][j] * 1e3:g} mF")
        ax.axhline(tr["v_min"], color="black", ls=":", lw=0.7)
        ax.axhline(tr["v_max"], color="black", ls="--", lw=0.7)
        ax.set_title(f"{kind_label(site, kind, wake)}: {int(r.tasks.iloc[0])} tasks", fontsize=8)
        ax.legend(loc="lower right", fontsize=6, framealpha=0.85)
        ax.set_xlim(0, site.eval_dur / 3600)
    for ax in axes.flat[len(kinds):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("voltage (V)")
    for ax in axes[-1]:
        ax.set_xlabel("time (h)")
    fig.tight_layout()
    return _save(fig, tmp, f"fig_caps_{wake}")


def fig_timeline(ctx, tmp):
    site, ev = ctx.site, ctx.ev
    node, seed = site.test_nodes[0], site.test_seeds[0]
    tasks = [t.name for t in ctx.settings["tasks"]]
    fig, axes = plt.subplots(len(site.wakes), 1, figsize=(FIG_W, 0.55 * len(site.kinds) * len(site.wakes) + 1.0),
                             squeeze=False, sharex=True)
    for ax, wake in zip(axes[:, 0], site.wakes):
        for i, kind in enumerate(site.kinds):
            r = ev[(ev.wake == wake) & (ev.kind == kind) & (ev.node == node) & (ev.seed == seed)]
            if r.empty:
                continue
            events = ctx.extras[r.name.iloc[0]]["events"]
            y = len(site.kinds) - 1 - i
            for ti, t in enumerate(tasks):
                times = [tt / 3600 for name, tt in events
                         if name == f"done:{t}" or (t == "rx" and name == "report")]
                if times:
                    ax.eventplot(times, lineoffsets=y, linelengths=0.55, linewidths=0.8,
                                 colors=TASK_COLORS[ti % len(TASK_COLORS)])
            rep = [tt / 3600 for name, tt in events if name == "report"]
            if rep:
                ax.eventplot(rep, lineoffsets=y + 0.38, linelengths=0.18, linewidths=0.8, colors="black")
        ax.set_yticks(range(len(site.kinds)), [kind_label(site, k, wake) for k in reversed(site.kinds)])
        ax.set_ylim(-0.6, len(site.kinds) - 0.3)
        ax.set_title(f"{wake} wake, {node}, seed {seed}")
        ax.grid(axis="y", visible=False)
    axes[-1, 0].set_xlabel("time (h)")
    axes[-1, 0].set_xlim(0, site.eval_dur / 3600)
    handles = [Patch(facecolor=TASK_COLORS[i % len(TASK_COLORS)], edgecolor="black", lw=0.3, label=t)
               for i, t in enumerate(tasks)] + [Patch(facecolor="black", label="report")]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), fontsize=7, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout()
    return _save(fig, tmp, "fig_timeline")


def fig_replan(ctx, tmp):
    site, ev = ctx.site, ctx.ev
    others = [k for k in site.kinds if k != "leacs"]
    fig, axes = plt.subplots(len(site.wakes), 1, figsize=(FIG_W, 2.7 * len(site.wakes)), squeeze=False)
    for ax, wake in zip(axes[:, 0], site.wakes):
        g = ev[ev.wake == wake].groupby(["kind", "node"])[["successful", "fallbacks", "forecast_gated"]].sum()
        x, labels, pos, top = [], [], 0.0, 1
        for kind in others:
            forecast = ctx.arms.get(kind, {}).get("replan_trigger") == "forecast"
            for node in site.test_nodes:
                s = g.loc[(kind, node)] if (kind, node) in g.index else pd.Series(0, index=g.columns)
                ax.bar(pos, s.successful, 0.4 if forecast else 0.8, color="#0072B2",
                       edgecolor="black", linewidth=0.3, align="edge" if forecast else "center")
                ax.bar(pos, s.fallbacks, 0.4 if forecast else 0.8, bottom=s.successful, color="#D55E00",
                       edgecolor="black", linewidth=0.3, align="edge" if forecast else "center")
                if forecast:
                    ax.bar(pos - 0.4, s.forecast_gated, 0.4, align="edge", color="white", hatch="////",
                           edgecolor="0.4", linewidth=0.3)
                top = max(top, s.successful + s.fallbacks, s.forecast_gated)
                x.append(pos)
                labels.append(f"{node}/{kind_short(kind)}")
                pos += 1
            pos += 0.6
        ax.set_xticks(x, labels, rotation=45, ha="right", fontsize=6.5)
        ax.set_ylabel("count (sum over seeds)")
        ax.set_title(f"{wake} wake")
        ax.set_ylim(0, top * 1.25)
    handles = [Patch(facecolor="#0072B2", edgecolor="black", lw=0.3, label="successful replans"),
               Patch(facecolor="#D55E00", edgecolor="black", lw=0.3, label="fallbacks (solve failed)"),
               Patch(facecolor="white", edgecolor="0.4", hatch="////", lw=0.3, label="forecast gated")]
    fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout()
    return _save(fig, tmp, "fig_replan")


def fig_wake(ctx, tmp):
    site, ev = ctx.site, ctx.ev
    wx, wy = site.wakes[0], site.wakes[1]
    fig, axes = plt.subplots(1, len(site.kinds), figsize=(FIG_W, 2.2), squeeze=False)
    for ax, kind in zip(axes[0], site.kinds):
        a = ev[(ev.wake == wx) & (ev.kind == kind)].set_index(["node", "seed"]).tph
        b = ev[(ev.wake == wy) & (ev.kind == kind)].set_index(["node", "seed"]).tph
        j = pd.concat([a.rename("x"), b.rename("y")], axis=1, join="inner").reset_index()
        for node, g in j.groupby("node"):
            ax.scatter(g.x, g.y, s=12, color=node_color(ctx, node), label=node, zorder=3)
        top = max(1.0, j.x.max(), j.y.max()) * 1.08
        ax.plot([0, top], [0, top], color="0.4", lw=0.7, ls="--")
        ax.set_xlim(0, top)
        ax.set_ylim(0, top)
        ax.set_aspect("equal")
        ax.set_title(kind_label(site, kind) if kind != "leacs" else
                     "LEACS " + "/".join(site.plans.get(w, "?") for w in (wx, wy)), fontsize=7.5)
        ax.set_xlabel(f"{wx} tasks/h")
    axes[0][0].set_ylabel(f"{wy} tasks/h")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(l), fontsize=7, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    return _save(fig, tmp, "fig_wake")


# --- PDF ------------------------------------------------------------------------------
NUMERIC = re.compile(r"[-+\u2212\u00d7]?[\d.,/]+(e[-+]?\d+)?\s*%?(\s*\([-\d.,\u2013\s]+\))?|n/a|\u2014")
CELL_PAD = 3


def column_widths(header, rows, font):
    """Natural column widths (widest cell, header words may wrap); when the
    table is wider than the frame, shrink the columns that can wrap, never
    below their longest word."""
    natural, minimum = [], []
    for c, h in enumerate(header):
        cells = [r[c] for r in rows]
        words = [w for v in cells for w in v.split()] + h.split()
        word = max([stringWidth(w, "Helvetica-Bold", font) for w in h.split()]
                   + [stringWidth(w, "Helvetica", font) for w in words] + [font])
        head = min(stringWidth(h, "Helvetica-Bold", font), 75)     # short headers stay on one line
        cell = max([stringWidth(v, "Helvetica", font) for v in cells] + [word, head])
        natural.append(min(cell, 0.45 * FRAME_W) + 2 * CELL_PAD + 1)
        minimum.append(min(word, 0.45 * FRAME_W) + 2 * CELL_PAD + 1)
    excess = sum(natural) - FRAME_W
    if excess <= 0:
        return natural
    slack = sum(n - m for n, m in zip(natural, minimum))
    if slack >= excess:
        return [n - (n - m) * excess / slack for n, m in zip(natural, minimum)]
    return [m * FRAME_W / sum(minimum) for m in minimum]


class Doc:
    """Story builder: numbered figures, grey-header tables, escaped text."""

    def __init__(self, title):
        self.title = title
        self.story = []
        self.n_fig = 0
        base = dict(fontName="Helvetica", fontSize=9, leading=12)
        self.s_body = ParagraphStyle("body", spaceAfter=5, **base)
        self.s_bullet = ParagraphStyle("bullet", leftIndent=12, bulletIndent=2, spaceAfter=3, **base)
        self.s_title = ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=18, leading=23,
                                      alignment=TA_CENTER, spaceAfter=24)
        self.s_h1 = ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=16, leading=20, spaceAfter=10)
        self.s_h2 = ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=11, leading=14,
                                   spaceBefore=8, spaceAfter=5, keepWithNext=1)
        self.s_lead = ParagraphStyle("lead", parent=self.s_body, keepWithNext=1)
        self.s_caption = ParagraphStyle("caption", fontName="Helvetica", fontSize=8, leading=10,
                                        textColor=CAPTION_C, spaceAfter=10)

    def h1(self, text):
        self.story += [PageBreak(), Paragraph(escape(text), self.s_h1)]

    def h2(self, text):
        self.story.append(Paragraph(escape(text), self.s_h2))

    def p(self, markup, lead=False):
        """markup: dynamic parts already escaped. lead: kept on the page of what follows."""
        self.story.append(Paragraph(markup, self.s_lead if lead else self.s_body))

    def bullets(self, items):
        for m in items:
            self.story.append(Paragraph(m, self.s_bullet, bulletText="\u2022"))

    def table(self, header, rows, font=7.5, widths=None, bold_last=False):
        if not rows:
            self.p("<i>(no rows)</i>")
            return
        rows = [[str(c) for c in r] for r in rows]
        ncol = len(header)
        if ncol > 11 and font > 6.5:
            font = 6.5
        numeric = []
        for c in range(ncol):
            vals = [r[c].strip() for r in rows if r[c].strip()]
            numeric.append(bool(vals) and all(NUMERIC.fullmatch(v) for v in vals)
                           and any(v not in ("n/a", "\u2014") for v in vals))
        s_l = ParagraphStyle("cell", fontName="Helvetica", fontSize=font, leading=font + 1.6)
        s_r = ParagraphStyle("cellr", parent=s_l, alignment=TA_RIGHT)
        s_h = ParagraphStyle("head", parent=s_l, fontName="Helvetica-Bold")
        s_hr = ParagraphStyle("headr", parent=s_h, alignment=TA_RIGHT)
        if widths is None:
            widths = column_widths(header, rows, font)
        data = [[Paragraph(escape(h), s_hr if numeric[c] else s_h) for c, h in enumerate(header)]]
        for r in rows:
            data.append([Paragraph(escape(v), s_r if numeric[c] else s_l) for c, v in enumerate(r)])
        style = [("BACKGROUND", (0, 0), (-1, 0), HEAD_BG), ("GRID", (0, 0), (-1, -1), 0.25, GRID_C),
                 ("VALIGN", (0, 0), (-1, -1), "TOP"),
                 ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
                 ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]
        if bold_last:
            style.append(("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#F2F2F2")))
        t = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
        t.setStyle(TableStyle(style))
        self.story += [t, Spacer(1, 8)]

    def figure(self, path, caption):
        if not path:
            return
        iw, ih = ImageReader(path).getSize()
        w = FRAME_W
        h = w * ih / iw
        if h > FRAME_H - 60:
            h = FRAME_H - 60
            w = h * iw / ih
        self.n_fig += 1
        self.story.append(KeepTogether([
            Image(path, w, h), Spacer(1, 3),
            Paragraph(f"<b>Figure {self.n_fig}.</b> {escape(caption)}", self.s_caption)]))

    def build(self, output):
        def footer(canvas, doc):
            canvas.saveState()
            canvas.setFont("Helvetica", 7)
            canvas.drawString(PAGE_MARGIN, 0.45 * inch, self.title.lower())
            canvas.drawRightString(letter[0] - PAGE_MARGIN, 0.45 * inch, f"page {doc.page}")
            canvas.restoreState()

        doc = SimpleDocTemplate(output, pagesize=letter, leftMargin=PAGE_MARGIN, rightMargin=PAGE_MARGIN,
                                topMargin=PAGE_MARGIN, bottomMargin=PAGE_MARGIN, title=self.title,
                                author="report_source.py")
        doc.build(self.story, onFirstPage=footer, onLaterPages=footer)


def code(text):
    return f'<font face="Courier" size="8">{escape(str(text))}</font>'


# --- report sections -------------------------------------------------------------------
def checks_table(ctx):
    """Integrity checks as (check, passed, detail)."""
    site, df = ctx.site, ctx.df
    out = []
    out.append(("progress lines parse", ctx.bad_lines == 0,
                f"{ctx.n_lines - ctx.bad_lines}/{ctx.n_lines} lines"))
    names = [r["name"] for r in ctx.recs]
    dups = [n for n, c in Counter(names).items() if c > 1]
    out.append(("progress names unique", not dups, f"{len(set(names))} names" + (f"; duplicates {dups[:3]}" if dups else "")))
    pk = Counter(df.name)
    pdups = [n for n, c in pk.items() if c > 1]
    missing = sorted(set(names) - set(pk))
    out.append(("every progress name has a pickle", not missing,
                f"{len(set(names)) - len(missing)}/{len(set(names))}" + (f"; missing {missing[:3]}" if missing else "")))
    out.append(("every pickle has a progress record", not ctx.orphans and not pdups,
                f"{len(df)}/{ctx.n_pickles} pickles" + (f"; orphans {[o[0] for o in ctx.orphans[:3]]}" if ctx.orphans else "")
                + (f"; same name twice {pdups[:3]}" if pdups else "")))
    out.append(("file stem == config.startup_hash", bool(df.hash_ok.all()), f"{int(df.hash_ok.sum())}/{len(df)}"))
    ok_t = np.isclose(df.tph, df.tph_rec, rtol=0, atol=1e-9) & np.isclose(df.rph, df.rph_rec, rtol=0, atol=1e-9)
    out.append(("recomputed tasks/h and reports/h == record", bool(ok_t.all()), f"{int(ok_t.sum())}/{len(df)} runs"))
    out.append(("recomputed summary == summary.csv", ctx.summary_ok, ctx.summary_detail))
    if site.has_rank:
        rc = ctx.rank_checks
        top_ok = bool(len(rc)) and all(rc.top == rc.eval_plan) and len(rc) == len(site.wakes)
        out.append(("ranking top plan == eval LEACS plan", top_ok,
                    "; ".join(f"{r.wake}: {r.top} vs {r.eval_plan}" for _, r in rc.iterrows()) or "no ranking CSVs"))
        mean_ok = bool(len(rc)) and all((rc.max_diff <= 0.05) & (rc.common == rc.n_csv) & (rc.common == rc.n_pkl))
        out.append(("ranking CSV means == rank pickles", mean_ok,
                    "; ".join(f"{r.wake}: {r.common}/{r.n_csv} plans, max |diff| {r.max_diff:.3f}"
                              for _, r in rc.iterrows())))
    end = (df.t_end - df.duration).abs() < 1e-6
    out.append(("every run ends at its duration", bool(end.all()),
                f"{int(end.sum())}/{len(df)}; max |t_end - duration| {(df.t_end - df.duration).abs().max():.2g} s"))
    fi = int(df.n_failed.sum()) + int(df.n_ignore.sum())
    out.append(("no failed or ignored events", fi == 0,
                f"{int(df.n_failed.sum())} failed, {int(df.n_ignore.sum())} ignored"))
    out.append(("no unmatched sink power", bool((df.other_busy < 1e-9).all()),
                f"max unmatched busy {df.other_busy.max():.3g} s"))
    src = ctx.source
    if src.ok and np.isfinite(src.match):
        out.append(("source scale (pwr_src / h5 sample)", src.match >= 0.9,
                    f"{src.measured:.3f}; {fmt_pct(src.match, 2)} of {src.n_samples:,} samples equal it within 1e-6 "
                    f"(lookup index k {fmt_pct(src.at_k, 1)}, k+1 {fmt_pct(src.at_k1, 1)})"
                    + ("" if src.match >= 0.9 else f"; using {DEFAULT_SCALE} (models.py)")))
    else:
        out.append(("source scale (pwr_src / h5 sample)", False,
                    "not available" + (f": {src.error}" if src.error else "")))
    return out


def sec_title(doc, ctx):
    site = ctx.site
    doc.story.append(Spacer(1, 2.3 * inch))
    doc.story.append(Paragraph(escape(doc.title), doc.s_title))
    now = datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")
    doc.p(f"Generated: {escape(now)}")
    doc.p(f"Scope: {code(site.outdir)} ({ctx.n_files} files, {ctx.total_bytes / 1e6:.1f} MB).")
    doc.p(f"Generator of the data: {code(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'run_source.py'))}; "
          f"source data: {code(ctx.settings['fullpath'])}.")
    tr = (f"Train node {escape(str(site.train_node))} (seeds {seeds_text(site.train_seeds)}, {site.train_dur} s); "
          if site.has_rank else "No ranking phase; ")
    doc.p(tr + f"test nodes {escape(', '.join(site.test_nodes))} (seeds {seeds_text(site.test_seeds)}, "
          f"{site.eval_dur} s); wake rules {escape(', '.join(site.wakes))}.")


def leacs_gap(ctx, wake):
    """Chosen plan on the train node vs held-out nodes over the first window."""
    site, tt = ctx.site, ctx.train_test
    g = tt[tt.wake == wake].groupby("node").tph.mean()
    train = g.get(site.train_node, np.nan)
    test = g.reindex(site.test_nodes)
    return train, test


def zero_task_groups(ev):
    z = ev[ev.tasks == 0]
    return z.groupby(["wake", "kind", "node"]).seed.apply(sorted).reset_index()


def all_fell_back(ev, wake, kind):
    r = ev[(ev.wake == wake) & (ev.kind == kind)]
    tried = r[r.attempts > 0]
    return r.attempts.sum() > 0 and bool((tried.fallbacks == tried.attempts).all())


def sec_summary(doc, ctx):
    site, ev, s = ctx.site, ctx.ev, ctx.summary
    doc.h1("1. Executive summary")
    checks = ctx.checks
    failed = [c for c, ok, _ in checks if not ok]
    items = []
    n_rank = int((ctx.df.phase == "rank").sum())
    n_eval = len(ev)
    items.append(f"{ctx.n_pickles} result pickles ({ctx.pickle_bytes / 1e9:.2f} GB) and {len(ctx.recs)} progress "
                 f"records ({n_rank} rank, {n_eval} eval). Integrity: "
                 + (f"all {len(checks)} checks passed." if not failed else
                    f"<b>{len(failed)} of {len(checks)} checks failed</b>: {escape('; '.join(failed))}."))
    if site.has_rank:
        for wake, rk in ctx.rankings.items():
            top = rk.iloc[0]
            gap = (f"; runner-up {escape(rk.plan.iloc[1])} at {rk.tasks_per_h.iloc[1]:.1f}, "
                   f"{top.tasks_per_h - rk.tasks_per_h.iloc[1]:+.1f}" if len(rk) > 1 else "")
            items.append(f"LEACS plan, {escape(wake)} wake: <b>{escape(top.plan)}</b> "
                         f"({top.tasks_per_h:.1f} tasks/h on {escape(site.train_node)} over {site.train_dur} s"
                         f"{gap}).")
    for wake in site.wakes:
        parts = []
        for _, r in s[s.wake == wake].iterrows():
            t = f"{escape(kind_label(site, r.arm, wake))} {r.tasks_per_h:.2f}"
            if r.arm != "leacs":
                t += f" (\u00d7{fmt(r.factor)} vs LEACS, W/T/L {r.wtl}, {r.excluded} excluded)"
            parts.append(t)
        n = int(s[s.wake == wake].runs.max())
        items.append(f"Held-out mean tasks/h, {escape(wake)} wake ({n} runs per arm): " + "; ".join(parts) + ".")
    if site.has_rank and ctx.source.ok:
        st = ctx.source.table
        p_train = st.loc[site.train_node, "mean_train_mW"]
        p_test = st.loc[site.test_nodes, "mean_train_mW"]
        for wake in site.wakes:
            train, test = leacs_gap(ctx, wake)
            items.append(f"Train/test gap, {escape(wake)} wake: LEACS {escape(str(site.plans.get(wake)))} runs at "
                         f"{train:.0f} tasks/h on {escape(site.train_node)} vs {test.min():.0f}\u2013{test.max():.0f} "
                         f"on held-out nodes over the first {site.train_dur} s; source mean power there "
                         f"{p_train:.2f} mW vs {p_test.min():.2f}\u2013{p_test.max():.2f} mW "
                         f"(train/held-out {p_train / p_test.max():.1f}\u2013{p_train / p_test.min():.1f}\u00d7).")
    rp = []
    for wake in site.wakes:
        for kind in site.kinds:
            if kind == "leacs":
                continue
            r = ev[(ev.wake == wake) & (ev.kind == kind)]
            txt = (f"{escape(wake)}/{escape(kind_short(kind))}: {int(r.attempts.sum())} attempts, "
                   f"{int(r.successful.sum())} successful, {int(r.fallbacks.sum())} fallbacks")
            if all_fell_back(ev, wake, kind):
                txt = f"<b>{txt} (every replan fell back)</b>"
            rp.append(txt)
    items.append("Replanning (sums over runs): " + "; ".join(rp) + ".")
    ident = ctx.pairs[(ctx.pairs.equal == ctx.pairs.cells) & (ctx.pairs.cells > 0)]
    if len(ident):
        items.append("Bit-identical traces: " + "; ".join(
            f"<b>{escape(r.wake)} wake: {escape(kind_short(r.a))} = {escape(kind_short(r.b))} in "
            f"{r.equal}/{r.cells} cells</b>" for _, r in ident.iterrows()) + ".")
    else:
        items.append("No pair of arms has bit-identical traces in every cell of a wake.")
    z = zero_task_groups(ev)
    if len(z):
        items.append(f"{int((ev.tasks == 0).sum())} eval runs complete no task: " + "; ".join(
            f"{escape(r.wake)} {escape(kind_label(site, r.kind, r.wake))} on {escape(r.node)} (seeds {seeds_text(r.seed)})"
            for _, r in z.iterrows()) + ".")
    else:
        items.append("Every eval run completes at least one task.")
    doc.bullets(items)


def sec_design(doc, ctx):
    site, st, df = ctx.site, ctx.settings, ctx.df
    doc.h1("2. Experiment design")
    n_rank = int((df.phase == "rank").sum())
    n_eval = int((df.phase == "eval").sum())
    text = ""
    if site.has_rank:
        n_plans = {w: len(rk) for w, rk in ctx.rankings.items()}
        text += (f"The <b>rank</b> phase simulates every static LEACS plan ({escape(', '.join(f'{v} for {k}' for k, v in n_plans.items()))}) "
                 f"that fits the capacitor catalog with at most {st['cap_limit']} capacitors, on training node "
                 f"{escape(site.train_node)} for {site.train_dur} s with seeds {seeds_text(site.train_seeds)}, once per "
                 f"wake rule ({n_rank} runs); the plan with the highest mean tasks/h is LEACS's plan for that wake "
                 f"(ties: fewer capacitors, then less leakage). ")
    text += (f"The <b>eval</b> phase runs that plan and {len(site.kinds) - 1} Thimble arms on held-out nodes "
             f"{escape(', '.join(site.test_nodes))} for {site.eval_dur} s with seeds {seeds_text(site.test_seeds)} "
             f"({n_eval} runs). Runs with the same seed see the same task sequence (common random numbers), so arms "
             f"are compared cell by cell (same wake, node and seed).")
    doc.p(text)
    doc.h2("Settings")
    rows = [
        ("capacitor catalog (mF)", ", ".join(f"{c * 1e3:g}" for c in st["farads"])),
        ("v_min / v_max / initial voltage (V)", f"{st['v_min']:g} / {st['v_max']:g} / {st['v_init']:g}"),
        ("cap_limit M (capacitors per board)", st["cap_limit"]),
        ("power lines", st["p_lines"]),
        ("harvest routing", st["routing"]),
        ("a = P(analyze -> measure), b = P(rx -> tx)", f"{st['a']:g}, {st['b']:g}"),
        ("wake margin / charge band", f"{st['wake_margin']:g} / {st['charge_band']:g}"),
        ("source step dt (s) / downsample", f"{st['dt']:g} / {st['downsample']}"),
        ("source scale (simulated W per stored sample)",
         f"{ctx.source.scale:.3f}" + (" (measured)" if ctx.source.scale == ctx.source.measured else f" (models.py; measured {fmt(ctx.source.measured, 3)})")),
        ("source file", st["fullpath"]),
    ]
    doc.table(["parameter", "value"], rows, widths=[2.6 * inch, FRAME_W - 2.6 * inch])
    doc.h2("Tasks")
    names = [t.name for t in st["tasks"]]
    rows = []
    for t in st["tasks"]:
        tr = st["transitions"].get(t.name)
        nxt = ", ".join(f"{names[i]} {p:g}" for i, p in enumerate(np.asarray(tr, float)) if p > 0) if tr is not None else ""
        rows.append((t.name, f"{t.cost * 1e3:.4f}", f"{t.duration:.3f}", f"{t.cost * t.duration * 1e3:.4f}", nxt))
    doc.table(["task", "power (mW)", "duration (s)", "energy per run (mJ)", "next task (probability)"], rows)
    doc.h2("Arms")
    hdr = ["arm", "replan trigger", "replan depth", "qp weighting", "certificate", "freeze board",
           "cover board", "fallback", "forecast gate", "horizon", "risk", "visit rule", "visit depth"]
    rows = []
    for kind in site.kinds:
        if kind == "leacs":
            plans = ", ".join(f"{p} ({w})" for w, p in site.plans.items())
            rows.append([f"LEACS: fixed plan {plans}, never replans"] + ["\u2014"] * (len(hdr) - 1))
            continue
        a = ctx.arms.get(kind, {})
        rows.append([kind_label(site, kind)] + [str(a.get(f)) for f in ARM_FIELDS])
    doc.table(hdr, rows, font=6.5)
    doc.h2("Wake rules")
    doc.p(f"<b>vmax</b>: a sleeping node wakes when the capacitor of the task it resumes reaches v_max "
          f"({st['v_max']:g} V). <b>energy</b>: it wakes when that capacitor's usable energy "
          f"\u00bdC(V\u00b2 - v_min\u00b2) is at least wake margin ({st['wake_margin']:g}) \u00d7 (task power + "
          f"leakage) \u00d7 task duration, capped at a full charge. LEACS's own rule is vmax; both rules are run for "
          f"every arm.")


def sec_inventory(doc, ctx):
    df = ctx.df
    doc.h1("3. Inventory & integrity")
    doc.h2("Files")
    rows = []
    for f, size, mtime in ctx.files:
        rows.append((f, f"{size:,}", f"{size / 1e6:.2f}", mtime))
    rows.append((f"Total ({ctx.n_files} files)", f"{ctx.total_bytes:,}", f"{ctx.total_bytes / 1e6:.2f}", ""))
    doc.table(["path", "size (bytes)", "size (MB)", "modified"], rows, bold_last=True)
    doc.h2("Runs")
    rows = []
    for (phase, wake, kind), g in df.groupby(["phase", "wake", "kind"], sort=False):
        rows.append((phase, wake, kind, len(g), ", ".join(sorted(g.node.unique(), key=natural_key)),
                     seeds_text(sorted(g.seed.unique())), ", ".join(str(d) for d in sorted(g.duration.unique()))))
    doc.table(["phase", "wake", "kind", "runs", "nodes", "seeds", "duration (s)"], rows)
    doc.h2("Checks")
    doc.table(["check", "result", "detail"], [(c, "pass" if ok else "FAIL", d) for c, ok, d in ctx.checks],
              widths=[2.2 * inch, 0.5 * inch, FRAME_W - 2.7 * inch])
    doc.h2("Solver step")
    rows = []
    for (phase, kind), g in df.groupby(["phase", "kind"], sort=False):
        rows.append((phase, kind, len(g), f"{g.dt_med.median() * 1e3:.2f}", f"{g.dt_med.min() * 1e3:.2f}",
                     f"{g.dt_med.max() * 1e3:.2f}", f"{int(g.samples.median()):,}"))
    doc.table(["phase", "kind", "runs", "median dt (ms)", "min (ms)", "max (ms)", "median samples"], rows)
    doc.p("The time axis of each run is non-uniform; dt is the median spacing within a run.")


def sec_source(doc, ctx, figs):
    site, src = ctx.site, ctx.source
    doc.h1("4. Source traces")
    if not src.ok:
        doc.p(f"The source file {code(src.path)} could not be read ({escape(src.error)}); no trace statistics.")
        return
    st = ctx.settings
    doc.p(f"Each node's trace is read as the simulator reads it: every {st['downsample']}th stored sample "
          f"(one per {st['dt']:g} s); at time t BonitoSource.get_power returns the first of these at or after t "
          f"(index k), multiplied by a scale. The scale is measured from the {src.n_samples:,} connected samples "
          f"(simulated source power &gt; 1e-8 W) of the first-seed LEACS eval runs: {fmt_pct(src.match, 2)} of them "
          f"equal {src.measured:.3f} \u00d7 the stored sample at k ({fmt_pct(src.at_k, 1)}) or at k+1 "
          f"({fmt_pct(src.at_k1, 1)}), k taken at the recorded sample time. "
          + (f"All numbers below use {src.scale:.3f}." if src.match >= 0.9 else
             f"That is too few; all numbers below use {DEFAULT_SCALE}, the factor in models.py."))
    rows = []
    for node, r in src.table.iterrows():
        rows.append((node, r.role, fmt(r.mean_train_mW, 3), fmt(r.mean_eval_mW, 3), fmt(r.energy_J, 3),
                     fmt_pct(r.frac_neg, 2)))
    first = f"mean mW, first {site.train_dur} s" if site.train_dur else "mean mW, train window"
    doc.table(["node", "role", first, f"mean mW, {site.eval_dur} s", f"energy (J), {site.eval_dur} s",
               "negative samples"], rows)
    doc.figure(figs.get("source"),
               f"Source power per node over the {site.eval_dur} s eval window, {SMOOTH_S}-s moving mean of the "
               f"stored samples (every {st['downsample']}th, one per {st['dt']:g} s) \u00d7 {src.scale:.3f}. "
               f"Training node in black; grey band = the first {site.train_dur} s (the ranking window); right: mean "
               f"over the eval window. Every controller on a node is offered this trace; what it harvests also "
               f"depends on routing.")


def sec_ranking(doc, ctx, figs):
    site = ctx.site
    doc.h1("5. LEACS plan ranking")
    doc.p(f"Plans are ranked on {escape(site.train_node)} by mean tasks/h over seeds "
          f"{seeds_text(site.train_seeds)} ({site.train_dur} s runs), then fewer capacitors, then less leakage. "
          f"A plan's digits give the capacitor (catalog index) of measure, analyze, tx and rx.")
    for wake, rk in ctx.rankings.items():
        doc.h2(f"Top 10, {wake} wake ({len(rk)} plans)")
        seeds = [c for c in rk.columns if c.startswith("seed")]
        rows = [[i + 1, r.plan, r.n_caps, f"{r.leak_W:.3e}", f"{r.tasks_per_h:.1f}"] + [f"{r[c]:.1f}" for c in seeds]
                for i, (_, r) in enumerate(rk.head(10).iterrows())]
        doc.table(["rank", "plan", "n_caps", "leak (W)", "tasks/h"] + seeds, rows)
    doc.figure(figs.get("ranking"),
               f"Every plan, sorted by mean tasks/h on {site.train_node} (dot) with the seed min\u2013max (bar); "
               f"colour = number of capacitors; red star = chosen plan.")
    doc.h2("Train node vs held-out nodes")
    tt = ctx.train_test
    seeds_all = sorted(tt.seed.unique())
    rows = []
    for wake in site.wakes:
        for node in [site.train_node] + site.test_nodes:
            g = tt[(tt.wake == wake) & (tt.node == node)].set_index("seed").tph
            rows.append([wake, site.plans.get(wake), node, "train" if node == site.train_node else "test"]
                        + [fmt(g.get(s, np.nan), 1) if s in g.index else "" for s in seeds_all] + [fmt(g.mean(), 1)])
    doc.table(["wake", "plan", "node", "role"] + [f"seed{s}" for s in seeds_all] + ["mean"], rows)
    doc.p(f"Tasks/h of the chosen plan over the first {site.train_dur} s: rank runs on the training node, eval runs "
          f"(events up to {site.train_dur} s) on the held-out nodes.")
    doc.figure(figs.get("train_test"),
               f"Chosen LEACS plan, tasks/h over the first {site.train_dur} s per node (mean over seeds, whiskers "
               f"min\u2013max). Training node in black.")


def cell_range(g):
    if g.empty:
        return "n/a"
    return f"{g.mean():.1f} ({g.min():.0f}\u2013{g.max():.0f})"


def sec_eval(doc, ctx, figs):
    site, ev, s = ctx.site, ctx.ev, ctx.summary
    doc.h1("6. Held-out evaluation")
    doc.h2("6.1 Summary")
    rows = []
    for _, r in s.iterrows():
        rows.append((r.wake, kind_label(site, r.arm, r.wake), r.runs, fmt(r.tasks_per_h), fmt(r.reports_per_h),
                     fmt(r.vs_leacs, 3), fmt(r.factor, 2), fmt_pct(r.wins),
                     r.wtl, "" if r.arm == "leacs" else r.excluded))
    doc.table(["wake", "arm", "runs", "tasks/h", "reports/h", "vs_leacs", "factor", "wins", "W/T/L", "excluded"], rows)
    doc.p(f"matches summary.csv: <b>{'yes' if ctx.summary_ok else 'no'}</b> ({escape(ctx.summary_detail)}). "
          f"vs_leacs = mean over cells of log(tasks/h arm / tasks/h LEACS) on the same node and seed, leaving out "
          f"cells where either run completed no task (excluded); factor = exp(vs_leacs); wins = share of the "
          f"included cells with a positive ratio (as summary.csv). W/T/L counts all cells, zeros included.")
    doc.h2("6.2 Per node")
    for wake in site.wakes:
        rows = []
        for node in site.test_nodes:
            rows.append([node] + [cell_range(ev[(ev.wake == wake) & (ev.kind == k) & (ev.node == node)].tph)
                                  for k in site.kinds])
        rows.append(["all"] + [cell_range(ev[(ev.wake == wake) & (ev.kind == k)].tph) for k in site.kinds])
        doc.p(f"<b>{escape(wake)} wake</b>, tasks/h mean (min\u2013max) over seeds {seeds_text(site.test_seeds)}:",
              lead=True)
        doc.table(["node"] + [kind_label(site, k, wake) for k in site.kinds], rows, bold_last=True)
    doc.figure(figs.get("headline"),
               "Held-out tasks/h per node and arm (mean over seeds, whiskers min\u2013max); 'all' = mean over every "
               "node and seed.")
    doc.figure(figs.get("paired"),
               "Paired log ratio Thimble / LEACS per (node, seed) cell, coloured by node; black dash = mean "
               "(vs_leacs). Open markers are cells left out of the mean because a run completed no task: bottom "
               "edge when only the Thimble run is zero, top edge when only LEACS is zero, on the zero line when both "
               "are. Tick labels give wins/ties/losses over all cells.")
    for wake in site.wakes:
        doc.figure(figs.get(f"cumulative_{wake}"),
                   f"{wake} wake: completed tasks over time per held-out node, seed {site.test_seeds[0]}, one step "
                   f"line per arm.")


def sec_energy(doc, ctx, figs):
    site, ev = ctx.site, ctx.ev
    tasks = [t.name for t in ctx.settings["tasks"]]
    doc.h1("7. Energy & load")
    doc.p("Means over every eval run of an arm. src E / sink E / cap E: the simulator's harvested, delivered and "
          "stored-at-end energies; load E and busy: zero-order hold of the sink power over the time axis, matched "
          "to each task's power; mJ/task = load E / completed tasks.")
    rows = []
    for wake in site.wakes:
        for kind in site.kinds:
            r = ev[(ev.wake == wake) & (ev.kind == kind)]
            rows.append([wake, kind_short(kind), fmt(r.src_E.mean(), 3), fmt(r.sink_E.mean(), 3),
                         fmt_pct(r.eff.mean(), 1), fmt(r.cap_E.mean(), 4), fmt(r.load_E.mean(), 3)]
                        + [fmt(r[f"busy_{t}"].mean(), 1) for t in tasks]
                        + [fmt(r.busy.mean(), 1), fmt(r.E_task.mean() * 1e3, 3)])
    doc.table(["wake", "arm", "src E (J)", "sink E (J)", "sink/src", "cap E (J)", "load E (J)"]
              + [f"busy {t} (s)" for t in tasks] + ["busy (s)", "mJ/task"], rows, font=6.5)
    doc.figure(figs.get("energy"),
               "Top: energy spent on tasks (J) per node and arm; bottom: delivered / harvested energy (%), means over "
               "seeds.")
    doc.figure(figs.get("busy"),
               "Busy seconds per task, per node and arm (mean over seeds), stacked by task.")


def sec_storage(doc, ctx, figs):
    site, ev = ctx.site, ctx.ev
    doc.h1("8. Storage & plans")
    doc.p("Board = capacitors the assigner placed (mF). Plans encode each task's capacitor as a catalog index, in "
          "the order measure, analyze, tx, rx; presolve = before any replan, final = at the end of the run.")
    rows = []
    for wake in site.wakes:
        for kind in site.kinds:
            r = ev[(ev.wake == wake) & (ev.kind == kind)]
            rows.append((wake, kind_short(kind), counts(r.board), counts(r.plan_presolve), counts(r.plan_final),
                         int((r.plan_final != r.plan_presolve).sum())))
    doc.table(["wake", "arm", "board (mF)", "presolve plan", "final plan", "runs final != presolve"], rows)
    node, seed = site.test_nodes[0], site.test_seeds[0]
    doc.h2(f"Capacitor voltages, {node} seed {seed}")
    rows = []
    for wake in site.wakes:
        for kind in site.kinds:
            r = ev[(ev.wake == wake) & (ev.kind == kind) & (ev.node == node) & (ev.seed == seed)]
            if r.empty:
                continue
            r = r.iloc[0]
            for j in r.board_idx:
                rows.append((wake, kind_short(kind), f"cap{j}", f"{ctx.settings['farads'][j] * 1e3:g}",
                             f"{r.v_final[j]:.3f}", f"{r.v_peak[j]:.3f}"))
    doc.table(["wake", "arm", "cap", "C (mF)", "final V", "max V"], rows)
    for wake in site.wakes:
        doc.figure(figs.get(f"caps_{wake}"),
                   f"{wake} wake, {node}, seed {seed}: voltage of every capacitor on the run's board and the sink "
                   f"voltage (grey); dotted = v_min, dashed = v_max.")
    doc.figure(figs.get("timeline"),
               f"Task completions over time, {node}, seed {seed}: one row per arm, ticks coloured by task; a report "
               f"(an rx completion that hands back to measure) is an rx tick with a black tick above it.")


def sec_replan(doc, ctx, figs):
    site, ev = ctx.site, ctx.ev
    doc.h1("9. Replanning")
    doc.p("Attempts: the depth trigger fires at every nonzero multiple of replan_depth reached by the task-to-task "
          "depth counter (attempts = depth // replan_depth); the forecast trigger attempts a replan whenever a "
          "check triggers and is not gated (attempts = triggers - gated). A failed solve restores the presolve plan "
          "and counts as a fallback; successful = attempts - fallbacks. No counter records whether a successful "
          "replan changed the plan.")
    rows = []
    for wake in site.wakes:
        for kind in site.kinds:
            if kind == "leacs":
                continue
            for node in site.test_nodes:
                r = ev[(ev.wake == wake) & (ev.kind == kind) & (ev.node == node)]
                rows.append((wake, kind_short(kind), node, int(r.depth.sum()), int(r.attempts.sum()),
                             int(r.successful.sum()), int(r.fallbacks.sum()), int(r.forecast_checks.sum()),
                             int(r.forecast_triggers.sum()), int(r.forecast_gated.sum())))
    doc.table(["wake", "arm", "node", "depth", "attempts", "successful", "fallbacks", "forecast checks",
               "triggers", "gated"], rows)
    doc.figure(figs.get("replan"),
               "Replans per arm and node (sum over seeds): successful (blue) and fallbacks (orange) stacked; "
               "hatched = forecast checks gated, for forecast-triggered arms.")
    doc.h2("Identical traces")
    doc.p("Two runs are identical when the SHA-256 over every trace array and the event log matches.")
    doc.table(["wake", "arm A", "arm B", "identical cells"],
              [(r.wake, kind_short(r.a), kind_short(r.b), f"{r.equal}/{r.cells}") for _, r in ctx.pairs.iterrows()])
    g = ctx.groups
    if len(g):
        doc.p("Seeds sharing one trace within an arm and node:", lead=True)
        doc.table(["wake", "arm", "node", "identical seeds"],
                  [(r.wake, kind_short(r.kind), r.node, r.text) for _, r in g.iterrows()])
    else:
        doc.p("No two seeds of an arm and node share a trace.")


def sec_wake(doc, ctx, figs):
    site, ev = ctx.site, ctx.ev
    wx = site.wakes[0]
    doc.h1("10. Wake-rule comparison")
    hdr = ["arm"] + [f"tasks/h {w}" for w in site.wakes]
    rows = []
    for kind in site.kinds:
        row = [kind_short(kind)] + [fmt(ev[(ev.wake == w) & (ev.kind == kind)].tph.mean()) for w in site.wakes]
        for wy in site.wakes[1:]:
            a = ev[(ev.wake == wx) & (ev.kind == kind)].set_index(["node", "seed"]).tph
            b = ev[(ev.wake == wy) & (ev.kind == kind)].set_index(["node", "seed"]).tph
            j = pd.concat([a.rename("x"), b.rename("y")], axis=1, join="inner")
            nz = j[(j.x > 0) & (j.y > 0)]
            lr = np.log(nz.y / nz.x).mean() if len(nz) else np.nan
            row += [fmt(lr, 3), fmt(math.exp(lr) if np.isfinite(lr) else np.nan),
                    f"{len(nz)}/{len(j)}", f"{int((j.y > j.x).sum())}/{int((j.y == j.x).sum())}/{int((j.y < j.x).sum())}"]
        rows.append(row)
    for wy in site.wakes[1:]:
        hdr += [f"log {wy}/{wx}", "factor", "cells used", f"W/T/L ({wy})"]
    doc.table(hdr, rows)
    doc.p(f"Paired over (node, seed) cells where both runs completed a task; W/T/L counts every cell, "
          f"a win meaning the {escape(', '.join(site.wakes[1:]))} wake completed more tasks.")
    doc.figure(figs.get("wake"),
               f"Tasks/h with the {site.wakes[1]} wake vs the {wx} wake, one point per (node, seed) cell, coloured "
               f"by node; dashed line y = x.")


def observations(ctx):
    site, ev = ctx.site, ctx.ev
    out = []
    for _, r in ctx.pairs.iterrows():
        if r.cells and r.equal == r.cells:
            out.append(f"{escape(r.wake)} wake: {escape(kind_label(site, r.a, r.wake))} and "
                       f"{escape(kind_label(site, r.b, r.wake))} produce bit-identical traces in all {r.cells} cells.")
    for wake in site.wakes:
        for kind in site.kinds:
            if kind != "leacs" and all_fell_back(ev, wake, kind):
                r = ev[(ev.wake == wake) & (ev.kind == kind)]
                out.append(f"{escape(wake)} wake, {escape(kind_label(site, kind))}: all {int(r.attempts.sum())} "
                           f"replan attempts fell back to the presolve plan (in {int((r.attempts > 0).sum())} of "
                           f"{len(r)} runs with attempts); it never ran a new plan.")
    z = zero_task_groups(ev)
    for _, r in z.iterrows():
        out.append(f"{escape(r.wake)} wake, {escape(kind_label(site, r.kind, r.wake))} completes no task on "
                   f"{escape(r.node)} (seeds {seeds_text(r.seed)}).")
    if len(ctx.groups):
        allg = ctx.groups[ctx.groups.text.str.startswith("all")]
        out.append(f"{len(ctx.groups)} (wake, arm, node) groups have seeds with identical traces"
                   + (f", {len(allg)} of them across all seeds: " + "; ".join(
                       f"{escape(r.wake)}/{escape(kind_short(r.kind))}/{escape(r.node)}" for _, r in allg.iterrows())
                      if len(allg) else "") + ".")
    if site.has_rank:
        for wake in site.wakes:
            train, test = leacs_gap(ctx, wake)
            if np.isfinite(train) and len(test) and train > 2 * test.max():
                text = (f"{escape(wake)} wake: LEACS {escape(str(site.plans.get(wake)))} completes "
                        f"{train:.0f} tasks/h on {escape(site.train_node)} in the first {site.train_dur} s, "
                        f"{train / test.max():.1f}\u00d7 the best held-out node ({test.max():.0f})")
                if ctx.source.ok:
                    st = ctx.source.table.mean_train_mW
                    text += (f"; the training node's mean source power over that window is {st[site.train_node]:.2f} "
                             f"mW vs at most {st[site.test_nodes].max():.2f} mW on a held-out node")
                out.append(text + ".")
    if len(set(site.plans.values())) > 1:
        out.append("LEACS chooses a different plan per wake rule: " +
                   ", ".join(f"{escape(p)} ({escape(w)})" for w, p in site.plans.items()) + ".")
    th = ev[ev.kind != "leacs"]
    changed = th[th.plan_final != th.plan_presolve]
    if len(changed):
        out.append(f"Thimble's final plan differs from its presolve plan in {len(changed)} of {len(th)} runs ("
                   + ", ".join(f"{escape(w)}/{escape(kind_short(k))} {len(g)}"
                               for (w, k), g in changed.groupby(["wake", "kind"])) + ").")
    else:
        out.append(f"Thimble's final plan equals its presolve plan in all {len(th)} runs.")
    return out


def sec_observations(doc, ctx):
    doc.h1("11. Observations")
    doc.bullets(observations(ctx))


def sec_caveats(doc, ctx):
    site, ev = ctx.site, ctx.ev
    doc.h1("12. Caveats")
    spread = ev.groupby(["wake", "node", "seed"]).src_E.agg(lambda x: (x.max() - x.min()) / x.max() if x.max() else 0)
    dts = ev.groupby("kind").dt_med.median().reindex(site.kinds)
    items = [
        "Only task completions are logged (one event per finished task, a report when rx hands back to measure); "
        "pauses and brownouts leave no event, so their timing is not reported.",
        f"Harvested energy depends on routing and storage state, so src E differs between arms on the same node "
        f"and seed (up to {fmt_pct(spread.max(), 0)} of the larger value, median {fmt_pct(spread.median(), 0)}).",
    ]
    if site.has_rank:
        items.append(f"LEACS is ranked on one node ({escape(site.train_node)}) over {site.train_dur} s runs with "
                     f"{len(site.train_seeds)} seeds, then evaluated on other nodes over {site.eval_dur} s.")
    items += [
        f"{len(site.test_seeds)} seeds per (wake, arm, node) cell; several cells repeat a trace across seeds "
        f"(Section 9), so the effective sample is smaller.",
        "The solver step differs between controllers: median dt " +
        ", ".join(f"{escape(kind_short(k))} {v * 1e3:.2f} ms" for k, v in dts.items()) + ".",
        f"Source power uses a scale of {ctx.source.scale:.3f} per stored sample"
        + (" (measured from the runs)." if ctx.source.scale == ctx.source.measured else
           f" (models.py; measurement {'unavailable' if not np.isfinite(ctx.source.measured) else 'inconsistent'})."),
    ]
    doc.bullets(items)


def sec_methods(doc, ctx):
    doc.h1("Appendix A \u2014 Methodology")
    doc.bullets([
        "Loading: each results/*.pkl is a sim.models.SimulationResults. Its config classes were pickled from "
        "run_source.py's __main__; they are loaded as plain attribute holders (pickle.Unpickler.find_class), so "
        "run_source.py is not imported and nothing is simulated. Pickles are matched to progress.jsonl by run name.",
        "Tasks: every logged event (done:measure, done:analyze, done:tx, done:rx, report); reports: report events; "
        "tasks/h = tasks \u00d7 3600 / duration.",
        "Load energy and busy time: zero-order hold over the run's time axis; an interval is busy with a task when "
        "the sink power equals that task's power (relative tolerance 1e-6); load E = \u03a3 power \u00d7 busy time.",
        "Replan attempts: depth // replan_depth for the depth trigger, forecast triggers - gated for the forecast "
        "trigger; successful = attempts - fallbacks.",
        "Paired log ratio: log(tasks/h arm / tasks/h LEACS) per (node, seed) cell, over cells where both are nonzero; "
        "factor = exp(mean).",
        "Trace hash: SHA-256 over every array of res.ts in sorted key order and the event list (name, time); first "
        "16 hex digits.",
        f"Source: h5 'data/&lt;node&gt;' every downsample-th value; the window (0, T] uses samples 1..T/dt, "
        f"\u00d7 scale; figure: moving mean over {SMOOTH_S} s.",
        "Software: Python " + escape(sys.version.split()[0]) + f", numpy {np.__version__}, pandas {pd.__version__}, "
        f"matplotlib {matplotlib.__version__}, reportlab {reportlab.Version}, h5py {h5py.__version__}.",
        "Inputs are only read; the PDF is the only file written.",
    ])


def sec_runs(doc, ctx):
    ev = ctx.ev
    doc.h1("Appendix B \u2014 Eval runs")
    rows = []
    for _, r in ev.iterrows():                     # canonical_order: wake, kind, node, seed
        rows.append((r.wake, kind_short(r.kind), r.node, r.seed, r.tasks, r.reports, fmt(r.tph, 1),
                     fmt(r.src_E, 3), fmt(r.sink_E, 3), fmt(r.load_E, 3), fmt(r.busy, 1), r.plan_final,
                     f"{r.attempts}/{r.fallbacks}", r.stem[:12]))
    doc.table(["wake", "arm", "node", "seed", "tasks", "reports", "tasks/h", "src E (J)", "sink E (J)",
               "load E (J)", "busy (s)", "final plan", "att/fb", "pickle"], rows, font=6.5)


def sec_full_rankings(doc, ctx):
    doc.h1("Appendix C \u2014 Full rankings")
    for wake, rk in ctx.rankings.items():
        doc.h2(f"{wake} wake")
        seeds = [c for c in rk.columns if c.startswith("seed")]
        rows = [[i + 1, r.plan, r.n_caps, f"{r.leak_W:.3e}", f"{r.tasks_per_h:.1f}"] + [f"{r[c]:.1f}" for c in seeds]
                for i, (_, r) in enumerate(rk.iterrows())]
        doc.table(["rank", "plan", "n_caps", "leak (W)", "tasks/h"] + seeds, rows)


# --- main ----------------------------------------------------------------------------------
def canonical_order(df, site, recs):
    """Runs by phase (file order), wake, kind, node (natural), seed, plan."""
    phases = list(dict.fromkeys(r["phase"] for r in recs))
    nodes = sorted(set(df.node), key=natural_key)
    rank = lambda order: (lambda v: order.index(v) if v in order else len(order))
    keys = dict(_p=df.phase.map(rank(phases)), _w=df.wake.map(rank(site.wakes)), _k=df.kind.map(rank(site.kinds)),
                _n=df.node.map(rank(nodes)))
    out = df.assign(**keys).sort_values(["_p", "_w", "_k", "_n", "seed", "plan"], na_position="first")
    return out.drop(columns=list(keys)).reset_index(drop=True)


def inventory(outdir, output):
    """Top-level files and the results/ directory as (path, bytes, mtime)."""
    files, n, total = [], 0, 0
    for f in sorted(os.listdir(outdir)):
        p = os.path.join(outdir, f)
        if os.path.abspath(p) == os.path.abspath(output):
            continue
        mt = lambda q: datetime.datetime.fromtimestamp(os.path.getmtime(q)).astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
        if os.path.isdir(p):
            sub = [os.path.join(p, g) for g in os.listdir(p)]
            size = sum(os.path.getsize(q) for q in sub if os.path.isfile(q))
            latest = max(sub, key=os.path.getmtime) if sub else p
            files.append((f"{f}/ ({len(sub)} files)", size, mt(latest)))
            n += len(sub)
        else:
            size = os.path.getsize(p)
            files.append((f, size, mt(p)))
            n += 1
        total += size
    return files, n, total


def main(outdir, output=None):
    start = time.time()
    outdir = os.path.abspath(outdir)
    name = os.path.basename(os.path.normpath(outdir)).removeprefix("template_")
    output = os.path.abspath(output or os.path.join(outdir, f"{name}_report.pdf"))
    plt.rcParams.update(STYLE)

    recs, n_lines, bad = read_progress(os.path.join(outdir, "progress.jsonl"))
    site = discover(outdir, recs)
    by_name = {r["name"]: r for r in recs}
    print(f"[{site.name}] {len(recs)} records; wakes {site.wakes}; kinds {site.kinds}; "
          f"train {site.train_node}; test {site.test_nodes}")

    df, extras, orphans, settings, arms, n_pickles = scan_results(site, by_name)
    df = canonical_order(df, site, recs)
    ev = df[df.phase == "eval"].copy()
    files, n_files, total_bytes = inventory(outdir, output)
    ctx = SimpleNamespace(site=site, recs=recs, n_lines=n_lines, bad_lines=bad, df=df, ev=ev, extras=extras,
                          orphans=orphans, settings=settings, arms=arms, n_pickles=n_pickles,
                          pickle_bytes=int(df["size"].sum()), files=files, n_files=n_files,
                          total_bytes=total_bytes)
    print(f"  scanned {len(df)} runs in {time.time() - start:.0f} s")

    ctx.source = read_source(site, settings, extras, df)
    ctx.all_nodes = ctx.source.nodes or sorted({site.train_node, *site.test_nodes} - {None}, key=natural_key)
    ctx.summary = summarize(site, ev)
    ctx.summary_ok, ctx.summary_detail = compare_summary(ctx.summary, os.path.join(outdir, "summary.csv"))
    ctx.pairs, ctx.groups = identity(site, ev)
    ctx.rankings, ctx.rank_checks = read_rankings(site, df) if site.has_rank else ({}, pd.DataFrame())
    ctx.train_test = train_test_table(ctx) if site.has_rank else pd.DataFrame()
    ctx.checks = checks_table(ctx)

    title = f"Bonito {site.name}: LEACS vs Thimble \u2014 Experiment Report"
    with tempfile.TemporaryDirectory() as tmp:
        figs = {}
        if ctx.source.ok:
            figs["source"] = fig_source(ctx, tmp)
        if site.has_rank:
            figs["ranking"] = fig_ranking(ctx, tmp)
            figs["train_test"] = fig_train_test(ctx, tmp)
        figs["headline"] = fig_headline(ctx, tmp)
        figs["paired"] = fig_paired(ctx, tmp)
        for wake in site.wakes:
            figs[f"cumulative_{wake}"] = fig_cumulative(ctx, tmp, wake)
            figs[f"caps_{wake}"] = fig_caps(ctx, tmp, wake)
        figs["energy"] = fig_energy(ctx, tmp)
        figs["busy"] = fig_busy(ctx, tmp)
        figs["timeline"] = fig_timeline(ctx, tmp)
        figs["replan"] = fig_replan(ctx, tmp)
        if len(site.wakes) >= 2:
            figs["wake"] = fig_wake(ctx, tmp)
        print(f"  {len(figs)} figures")

        doc = Doc(title)
        sec_title(doc, ctx)
        sec_summary(doc, ctx)
        sec_design(doc, ctx)
        sec_inventory(doc, ctx)
        sec_source(doc, ctx, figs)
        if site.has_rank:
            sec_ranking(doc, ctx, figs)
        sec_eval(doc, ctx, figs)
        sec_energy(doc, ctx, figs)
        sec_storage(doc, ctx, figs)
        sec_replan(doc, ctx, figs)
        if len(site.wakes) >= 2:
            sec_wake(doc, ctx, figs)
        sec_observations(doc, ctx)
        sec_caveats(doc, ctx)
        sec_methods(doc, ctx)
        sec_runs(doc, ctx)
        if site.has_rank:
            sec_full_rankings(doc, ctx)
        doc.build(output)
    print(f"wrote {output} ({doc.n_fig} figures) in {time.time() - start:.0f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="PDF report for one run_source.py experiment directory.")
    ap.add_argument("outdir", help="a template_<name> directory written by run_source.py")
    ap.add_argument("--output", default=None, help="PDF path (default: <outdir>/<name>_report.pdf)")
    args = ap.parse_args()
    main(args.outdir, args.output)
