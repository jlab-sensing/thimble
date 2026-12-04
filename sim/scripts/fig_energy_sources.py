#!/usr/bin/env python

"""Manuscript figure: energy per run of LEACS and the three Thimble variants on
every source (vmax wake, held-out traces), one panel per source. Each arm has
two bars, harvested (Source) and delivered to the load (Sinked), the mean over
the arm's runs; LEACS's bars carry their value in J, Thimble's their change
against LEACS. Replaces the manuscript's throughput table (Table 4).
    python fig_energy_sources.py [--root /home/mwmaster/catch] [--wake vmax]
Writes figures/energy_sources.{pdf,png}. Per-run numbers come from
bars_source.py (its runs_<wake>.csv cache in <root>/template_<source>/bars/,
built from the pickles on first use).
"""

import argparse
import os

import numpy as np
from matplotlib.patches import Patch

from bars_source import fmt_rel, fmt_val, load_runs, rel
from report_source import KIND_COLORS, STYLE, plt

SOURCES = ["stairs", "office", "cars"]      # the table's row order
KINDS = ["leacs", "thimble_noreplan", "thimble_depth", "thimble_risk"]
NAMES = {"leacs": "LEACS", "thimble_noreplan": "No Repl.", "thimble_depth": "Depth", "thimble_risk": "Risk"}
COL_W = 3.33                                # ACM sigconf \columnwidth, inches (figures.py)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
LABEL_FS = 5.8


def bar_labels(ax, pos, vals, base, kinds):
    for p, v, k in zip(pos, vals, kinds):
        txt = fmt_val(v) + " J" if k == "leacs" else fmt_rel(rel(np.array(v), np.array(base)).item()).replace("-", "\u2212")
        ax.annotate(txt, (v, p), xytext=(2, 0), textcoords="offset points", ha="left", va="center",
                    fontsize=LABEL_FS)


def main(root, wake):
    plt.rcParams.update(STYLE)
    fig, axes = plt.subplots(len(SOURCES), 1, figsize=(COL_W, 3.9), layout="constrained")
    y, h = np.arange(len(KINDS)), 0.42
    colors = [KIND_COLORS[k] for k in KINDS]
    for ax, src in zip(axes, SOURCES):
        outdir = os.path.join(root, f"template_{src}")
        df = load_runs(outdir, os.path.join(outdir, "bars"), wake, False)
        g = df.groupby("kind")[["src_E", "sink_E"]].mean().reindex(KINDS)
        n = df.groupby("kind").size().reindex(KINDS)
        assert n.notna().all(), f"{src}: missing arms {list(n[n.isna()].index)}"
        ax.barh(y - h / 2, g.src_E, h, color=colors, alpha=0.45, hatch="////", edgecolor="black", linewidth=0.4)
        ax.barh(y + h / 2, g.sink_E, h, color=colors, edgecolor="black", linewidth=0.4)
        bar_labels(ax, y - h / 2, g.src_E, g.src_E["leacs"], KINDS)
        bar_labels(ax, y + h / 2, g.sink_E, g.sink_E["leacs"], KINDS)
        ax.set_xlim(0, max(g.src_E.max(), g.sink_E.max()) * 1.2)
        ax.set_ylim(len(KINDS) - 0.5, -0.5)  # LEACS on top
        ax.set_yticks(y, [NAMES[k] for k in KINDS])
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="y", visible=False)
        ax.set_title(f"{src.capitalize()} ({n.min()} runs per arm)", loc="left", pad=2)
    axes[-1].set_xlabel("Energy per run (J)")
    handles = [Patch(facecolor="0.75", alpha=0.6, hatch="////", edgecolor="black", lw=0.4,
                     label="Harvested (source)"),
               Patch(facecolor="0.45", edgecolor="black", lw=0.4, label="Delivered (load)")]
    fig.legend(handles=handles, loc="outside upper center", ncol=2, frameon=False, fontsize=7,
               handlelength=1.6, columnspacing=1.5)
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        path = os.path.join(OUT, f"energy_sources.{ext}")
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"wrote {path}")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Energy per run of every arm across the sources.")
    ap.add_argument("--root", default="/home/mwmaster/catch", help="directory holding template_<source>/")
    ap.add_argument("--wake", default="vmax", help="wake rule (default: vmax)")
    args = ap.parse_args()
    main(args.root, args.wake)
