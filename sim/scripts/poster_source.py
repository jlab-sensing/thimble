#!/usr/bin/env python

"""Poster versions of three report_source.py figures, for one run_source.py
experiment directory (template_<name>):
  - poster_cumulative_<wake>: completed tasks over time per held-out node
    (first test seed), one line per arm, over the node's source power in grey
    (report Figures 6 and 7);
  - poster_busy: busy seconds per task, per node and arm, mean over seeds,
    in the report's task colours (report Figure 9).
Large type, one row of panels, each saved as PDF (vector) and 300-dpi PNG:
    python poster_source.py /home/mwmaster/catch/template_cars [--output DIR]
Default output: <outdir>/poster/. Inputs are only read; loading, numbers and
colours come from report_source.py.
"""

import argparse
import os
import time

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import blended_transform_factory

from report_source import (
    LINE_STYLES,
    SMOOTH_S,
    STYLE,
    TASK_COLORS,
    canonical_order,
    discover,
    kind_color,
    kind_label,
    plt,
    read_progress,
    read_source,
    scan_results,
)

# --- settings ---------------------------------------------------------------
POSTER_STYLE = dict(STYLE, **{
    "font.size": 13,
    "axes.labelsize": 14,
    "axes.titlesize": 14,
    "legend.fontsize": 13,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "axes.linewidth": 0.9,
    "lines.linewidth": 2.2,
    "grid.linewidth": 0.6,
})
POWER_FILL, POWER_EDGE = "0.86", "0.62"     # the grey underlay
PANEL_W, PANEL_H = 2.6, 2.6                 # inches per panel
DPI = 300
KIND_LETTERS = {"leacs": "L", "thimble_noreplan": "N", "thimble_depth": "D", "thimble_risk": "R"}


def letter(kind):
    return KIND_LETTERS.get(kind, kind.removeprefix("thimble_")[:3])


def _save(fig, out, name):
    paths = [os.path.join(out, f"{name}.{ext}") for ext in ("pdf", "png")]
    for p in paths:
        fig.savefig(p, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return paths


# --- figures ----------------------------------------------------------------
def poster_cumulative(ctx, out, wake):
    """Completed tasks per arm (lines, left axis) over the node's source
    power (grey, right axis, same scale in every panel)."""
    site, ev, src = ctx.site, ctx.ev, ctx.source
    seed, nodes, dur = site.test_seeds[0], site.test_nodes, site.eval_dur
    dt = ctx.settings["dt"]
    win = int(round(SMOOTH_S / dt))
    p_top = max(src.smooth[n].max() for n in nodes) * 1e3 * 1.05 if src.ok else 1
    fig, axes = plt.subplots(1, len(nodes), figsize=(PANEL_W * len(nodes), PANEL_H), squeeze=False)
    for i, (ax, node) in enumerate(zip(axes[0], nodes)):
        if src.ok:
            pw = ax.twinx()
            y = src.smooth[node] * 1e3
            tm = (np.arange(len(y)) + (win + 1) / 2) * dt / 60     # smooth[i] ends at sample (i + win) dt
            pw.fill_between(tm, 0, y, color=POWER_FILL, lw=0)
            pw.plot(tm, y, color=POWER_EDGE, lw=0.6)
            pw.set_ylim(0, p_top)
            pw.grid(False)
            if i == len(nodes) - 1:
                pw.set_ylabel("source power (mW)", color="0.4")
                pw.tick_params(axis="y", colors="0.4")
            else:
                pw.tick_params(axis="y", right=False, labelright=False)
            ax.set_zorder(pw.get_zorder() + 1)                  # task lines above the underlay
            ax.patch.set_visible(False)
        top = 0
        for kind in site.kinds:
            r = ev[(ev.wake == wake) & (ev.kind == kind) & (ev.node == node) & (ev.seed == seed)]
            if r.empty:
                continue
            times = np.sort([t for _, t in ctx.extras[r.name.iloc[0]]["events"]])
            n = len(times)
            ax.step(np.r_[0, times, dur] / 60, np.r_[0, np.arange(1, n + 1), n], where="post",
                    color=kind_color(site, kind), ls=LINE_STYLES[site.kinds.index(kind) % len(LINE_STYLES)])
            top = max(top, n)
        ax.set_ylim(0, max(1, top) * 1.1)
        ax.set_xlim(0, dur / 60)
        ax.set_xticks(np.linspace(0, dur / 60, 4))
        ax.set_title(node)
        ax.set_xlabel("time (min)")
        ax.yaxis.get_major_locator().set_params(integer=True)
    axes[0][0].set_ylabel("completed tasks")
    handles = [Line2D([], [], color=kind_color(site, k), ls=LINE_STYLES[i % len(LINE_STYLES)],
                      label=kind_label(site, k, wake)) for i, k in enumerate(site.kinds)]
    if src.ok:
        handles.append(Patch(facecolor=POWER_FILL, edgecolor=POWER_EDGE, lw=0.6, label="source power"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), bbox_to_anchor=(0.5, 1.0),
               frameon=False, handlelength=2.6)
    fig.tight_layout(w_pad=0.6)
    return _save(fig, out, f"poster_cumulative_{wake}")


def poster_busy(ctx, out):
    """Stacked busy seconds per task; one bar per arm (letter), grouped by node."""
    site, ev = ctx.site, ctx.ev
    tasks = [t.name for t in ctx.settings["tasks"]]
    k = len(site.kinds)
    fig, axes = plt.subplots(1, len(site.wakes), figsize=(6.4 * len(site.wakes), 3.6), squeeze=False)
    for ax, wake in zip(axes[0], site.wakes):
        g = ev[ev.wake == wake].groupby(["node", "kind"])[[f"busy_{t}" for t in tasks]].mean()
        x, labels, order, centers = [], [], [], []
        pos = 0.0
        for node in site.test_nodes:
            centers.append(pos + (k - 1) / 2)
            for kind in site.kinds:
                order.append((node, kind))
                x.append(pos)
                labels.append(letter(kind))
                pos += 1
            pos += 0.8
        bottom = np.zeros(len(order))
        for ti, t in enumerate(tasks):
            vals = np.array([g.loc[o, f"busy_{t}"] if o in g.index else 0 for o in order])
            ax.bar(x, vals, 0.85, bottom=bottom, color=TASK_COLORS[ti % len(TASK_COLORS)],
                   edgecolor="black", linewidth=0.5)
            bottom += vals
        ax.set_xticks(x, labels, fontsize=11)
        ax.tick_params(axis="x", length=0, pad=3)
        tr = blended_transform_factory(ax.transData, ax.transAxes)
        for c, node in zip(centers, site.test_nodes):
            ax.text(c, -0.13, node, transform=tr, ha="center", va="top", fontsize=13)
        ax.set_xlim(x[0] - 0.7, x[-1] + 0.7)
        ax.set_ylim(0, max(1, bottom.max()) * 1.08)
        ax.grid(axis="x", visible=False)
        ax.set_title(f"{wake} wake" + (f" (LEACS {site.plans[wake]})" if wake in site.plans else ""))
    axes[0][0].set_ylabel("busy time (s)")
    handles = [Patch(facecolor=TASK_COLORS[i % len(TASK_COLORS)], edgecolor="black", lw=0.5, label=t)
               for i, t in enumerate(tasks)]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), bbox_to_anchor=(0.5, 1.0), frameon=False)
    key = ", ".join(f"{letter(kd)} = {'LEACS' if kd == 'leacs' else kind_label(site, kd)}" for kd in site.kinds)
    fig.text(0.5, -0.02, key, ha="center", va="top", fontsize=12)
    fig.tight_layout(w_pad=1.5)
    return _save(fig, out, "poster_busy")


# --- main ---------------------------------------------------------------------
def main(outdir, output=None):
    start = time.time()
    outdir = os.path.abspath(outdir)
    out = os.path.abspath(output or os.path.join(outdir, "poster"))
    os.makedirs(out, exist_ok=True)
    recs, _, _ = read_progress(os.path.join(outdir, "progress.jsonl"))
    site = discover(outdir, recs)
    df, extras, _, settings, _, _ = scan_results(site, {r["name"]: r for r in recs})
    df = canonical_order(df, site, recs)
    ctx = type("Ctx", (), {})()
    ctx.site, ctx.df, ctx.ev, ctx.extras, ctx.settings = site, df, df[df.phase == "eval"], extras, settings
    ctx.source = read_source(site, settings, extras, df)
    if not ctx.source.ok:
        print(f"  source not readable ({ctx.source.error}); cumulative figures without the power underlay")
    plt.rcParams.update(POSTER_STYLE)
    paths = []
    for wake in site.wakes:
        paths += poster_cumulative(ctx, out, wake)
    paths += poster_busy(ctx, out)
    for p in paths:
        print(f"wrote {p}")
    print(f"runtime {time.time() - start:.0f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Poster figures for one run_source.py experiment directory.")
    ap.add_argument("outdir", help="a template_<name> directory written by run_source.py")
    ap.add_argument("--output", default=None, help="output directory (default: <outdir>/poster)")
    args = ap.parse_args()
    main(args.outdir, args.output)
