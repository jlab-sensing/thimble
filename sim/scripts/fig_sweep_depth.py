#!/usr/bin/env python

"""Manuscript heatmaps of the cars workload sweep, depth replanning only
(V_max wake), in the style of figures/cars_heatmaps*.png:
  - cars_heatmap_depth: (Depth - LEACS) / LEACS, mean tasks per hour per
    (a, b) cell; hatched where LEACS completed no task on some runs;
  - cars_heatmap_depth_replan: (Depth - No replan) / No replan;
  - cars_heatmap_depth_stacked: the two above as panels (a) over (b).
    python fig_sweep_depth.py [--sweep /home/mwmaster/catch/sweep_cars] [--wake vmax]
Reads <sweep>/progress.jsonl (tasks_per_h per run); writes figures/<name>.{pdf,png}.
"""

import argparse
import os

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Patch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from report_source import read_progress  # noqa: E402

plt.rcParams.update({                       # figures.py
    "font.size": 8, "axes.labelsize": 8.5, "axes.titlesize": 8.5,
    "legend.fontsize": 7.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.linewidth": 0.6, "lines.linewidth": 1.4, "savefig.dpi": 300, "pdf.fonttype": 42,
    "hatch.linewidth": 0.5,
})
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
FIGSIZE = (3.0, 2.75)                       # one panel plus colour bar
LABELED = [0.05, 0.5, 0.95]                 # tick labels; the other cells get bare ticks


def load(sweep, wake):
    recs, _, _ = read_progress(os.path.join(sweep, "progress.jsonl"))
    df = pd.DataFrame([r for r in recs if r.get("phase") == "sweep" and r.get("wake") == wake])
    if df.empty:
        raise SystemExit(f"{sweep}: no sweep runs with wake rule '{wake}'")
    return df


def grid(df, kind, base):
    """Percent change of kind's mean tasks/h against base's, as a (b, a) array with b
    ascending, plus the axes' values and LEACS's zero-task flag per cell."""
    m = df.groupby(["b", "a", "kind"]).tasks_per_h.mean().unstack("kind")
    a_vals, b_vals = sorted(df.a.unique()), sorted(df.b.unique())
    pct = (100 * (m[kind] / m[base] - 1)).unstack("a").reindex(index=b_vals, columns=a_vals)
    zero = (df[df.kind == "leacs"].assign(z=lambda d: d.tasks_per_h == 0).groupby(["b", "a"]).z.any()
            .unstack("a").reindex(index=b_vals, columns=a_vals))
    return pct.to_numpy(), a_vals, b_vals, zero.to_numpy()


def fmt(v):
    r = int(round(v))
    return "0" if r == 0 else f"{r:+d}".replace("-", "\u2212")


def draw(fig, ax, panel, xlabel=True):
    """One heatmap with its colour bar on ax. panel: dict(pct, a_vals, b_vals, cmap,
    norm, cbar_label, title, hatch)."""
    pct, a_vals, b_vals, norm, hatch = (panel[k] for k in ("pct", "a_vals", "b_vals", "norm", "hatch"))
    im = ax.imshow(pct, origin="lower", cmap=panel["cmap"], norm=norm, aspect="equal")
    for i in range(len(b_vals)):
        for j in range(len(a_vals)):
            r, g, b, _ = im.cmap(im.norm(pct[i, j]))
            dark = 0.299 * r + 0.587 * g + 0.114 * b < 0.42
            ax.text(j, i, fmt(pct[i, j]), ha="center", va="center", fontsize=7.5,
                    color="white" if dark else "black")
            if hatch is not None and hatch[i, j]:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, hatch="///",
                                           edgecolor="0.35", linewidth=0))
    ax.set_xticks(range(len(a_vals)), [f"{v:g}" if v in LABELED and xlabel else "" for v in a_vals])
    ax.set_yticks(range(len(b_vals)), [f"{v:g}" if v in LABELED else "" for v in b_vals])
    if xlabel:
        ax.set_xlabel(r"$a$ = P(A$\rightarrow$M)")
    ax.set_ylabel(r"$b$ = P(R$\rightarrow$T)")
    ax.set_title(panel["title"])
    lo, hi = norm.vmin, norm.vmax
    cb = fig.colorbar(im, cax=ax.inset_axes([1.06, 0, 0.07, 1]), ticks=np.linspace(lo, hi, 5 if lo < 0 else 6))
    cb.set_label(panel["cbar_label"])
    cb.outline.set_linewidth(0.6)


def hatch_legend(fig, panels):
    if any(p["hatch"] is not None and p["hatch"].any() for p in panels):
        fig.legend(handles=[Patch(facecolor="white", hatch="///", edgecolor="0.35",
                                  label="LEACS completed no task on some runs")],
                   loc="outside upper center", frameon=False)


def single(panel):
    fig, ax = plt.subplots(figsize=FIGSIZE, layout="constrained")
    draw(fig, ax, panel)
    hatch_legend(fig, [panel])
    return fig


def stacked(panels):
    """Panels one over another, sharing the a axis. Each title names the panel's
    reference, (a) Depth vs LEACS, (b) Depth vs No replan, so the colour bars can
    carry the short label."""
    fig, axes = plt.subplots(len(panels), 1, figsize=(FIGSIZE[0], 0.2 + 2.1 * len(panels)),
                             layout="constrained", sharex=True)
    for i, (ax, p) in enumerate(zip(axes, panels)):
        draw(fig, ax, dict(p, title=f"({chr(97 + i)}) Depth vs {p['base']}, {p['wake']}",
                           cbar_label=f"\u0394 vs {p['base']},\ntasks per hour (%)"),
             xlabel=i == len(panels) - 1)
    hatch_legend(fig, panels)
    return fig


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        path = os.path.join(OUT, f"{name}.{ext}")
        fig.savefig(path, bbox_inches="tight")
        print(f"wrote {path}")
    plt.close(fig)


def main(sweep, wake):
    df = load(sweep, wake)
    name = os.path.basename(os.path.normpath(sweep)).removeprefix("sweep_")
    wake_tex = r"$V_{\mathrm{max}}$" if wake == "vmax" else f"{wake} wake"
    title = f"Depth, {wake_tex}"

    pct, a_vals, b_vals, zero = grid(df, "thimble_depth", "leacs")
    vs_leacs = dict(pct=pct, a_vals=a_vals, b_vals=b_vals, cmap="Blues", norm=plt.Normalize(0, 50),
                    cbar_label="(Depth \u2212 LEACS) / LEACS,\ntasks per hour (%)", title=title, hatch=zero,
                    base="LEACS", wake=wake_tex)
    pct, a_vals, b_vals, _ = grid(df, "thimble_depth", "thimble_noreplan")
    lim = max(10, np.ceil(np.nanmax(np.abs(pct)) / 5) * 5)
    vs_noreplan = dict(pct=pct, a_vals=a_vals, b_vals=b_vals, cmap="RdBu", norm=TwoSlopeNorm(0, -lim, lim),
                       cbar_label="(Depth \u2212 No replan) / No replan,\ntasks per hour (%)", title=title,
                       hatch=None, base="No replan", wake=wake_tex)

    save(single(vs_leacs), f"{name}_heatmap_depth")
    save(single(vs_noreplan), f"{name}_heatmap_depth_replan")
    save(stacked([vs_leacs, vs_noreplan]), f"{name}_heatmap_depth_stacked")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Depth-replanning heatmaps of a workload sweep.")
    ap.add_argument("--sweep", default="/home/mwmaster/catch/sweep_cars", help="sweep directory")
    ap.add_argument("--wake", default="vmax", help="wake rule (default: vmax)")
    args = ap.parse_args()
    main(args.sweep, args.wake)
