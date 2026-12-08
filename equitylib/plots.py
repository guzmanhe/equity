"""Matplotlib helpers shared by the analysis modules, following the State of Multilinguality figure style guide
(https://github.com/ms0017/clear_figure_style_guide, vendored as :mod:`equitylib.clear_style`).

Rules applied here: grey for every mark by default; colour for a handful of recurring models (``HIGHLIGHT``); direct
labels instead of legends where they fit; a headline (the finding) and a subtitle above each figure, added last with
:func:`finish`; lower-case axis labels with the unit in brackets; vector PDF + SVG + 300 dpi PNG + a CSV of the plotted
numbers for every figure."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from . import clear_style as cs

cs.apply()

INK, INK2, MUTED, CONTEXT = cs.INK, cs.INK2, cs.MUTED, cs.CONTEXT
DAGGER = "†"

# The recurring models: colour follows the model in every figure (guide, section 3). Names are bare model names.
HIGHLIGHT = {k.split("/")[-1]: v for k, v in cs.MODEL_COLOURS.items()}
# Two more recurring models for this analysis (the guide's MODEL_COLOURS has four): the guide's yellow, and a purple that is
# distinct from the blue, orange, aqua, yellow and pink already in use.
HIGHLIGHT.update({"gpt-6-astra": cs.CATEGORICAL[3], "muse-wonder": "#7c5cbf"})

DIR_MARKERS = {"en-x": "o", "x-en": "^"}
DIR_NAMES = {"en-x": "English to X", "x-en": "X to English"}
DIR_FIT_STYLE = {"en-x": (0, (1, 2)), "x-en": (0, (4, 2))}


def short(model: str, flagged=None) -> str:
    """Display name; a dagger marks models in ``flagged``."""
    return model.split("/")[-1] + (DAGGER if flagged is not None and model in flagged else "")


def color_of(model: str) -> str:
    """The model's fixed colour if it is one of the highlighted models, otherwise context grey."""
    return HIGHLIGHT.get(model.split("/")[-1], CONTEXT)


def is_spot(model: str) -> bool:
    return model.split("/")[-1] in HIGHLIGHT


def new_axes(figsize=(cs.DOUBLE, 3.8), **kw):
    return plt.subplots(figsize=figsize, **kw)


def finish(fig, path: str | Path, headline: str, subtitle: str, data: pd.DataFrame | None = None) -> Path:
    """Title block (``cs.frame``, called last) and export: .pdf .svg .png (300 dpi) and .csv of the plotted numbers."""
    cs.frame(fig, headline, subtitle)
    base = Path(path).with_suffix("")
    cs.save(fig, base, data=data)
    return base.with_suffix(".png")


def cost_axis(ax, axis="x", lo=None, hi=None):
    """Plain dollar ticks on a log axis ($0.25, $1, $4), not powers of ten."""
    a = ax.xaxis if axis == "x" else ax.yaxis
    lim = ax.get_xlim() if axis == "x" else ax.get_ylim()
    lo, hi = lo or lim[0], hi or lim[1]
    nice = [v for v in (0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32) if lo <= v <= hi]
    if len(nice) > 6:
        nice = nice[::2]
    a.set_major_locator(mticker.FixedLocator(nice))
    a.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"${v:g}"))
    a.set_minor_formatter(mticker.NullFormatter())


def key_legend(ax, handles, ncol=4, y=-0.2):
    """Legend under the panel, no frame."""
    return ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol, handletextpad=0.3, columnspacing=1.4)


def _direction_handles(directions, spot, hollow_label=None, flagged=False, frontier=False, fit=False, connect=True):
    h = [plt.Line2D([], [], marker=DIR_MARKERS[d], ls="", color=INK2, ms=4.5, label=DIR_NAMES[d]) for d in directions]
    h.append(plt.Line2D([], [], marker="o", ls="", color=CONTEXT, ms=4.5, label="other models"))
    if hollow_label:
        h.append(plt.Line2D([], [], marker="o", ls="", markerfacecolor="white", color=INK2, ms=4.5, label=hollow_label))
    if flagged:
        h.append(plt.Line2D([], [], marker="^", ls="", markerfacecolor="white", markeredgecolor=INK2, ms=5, label=f"reproduces the English reference (hatched)"))
    if frontier:
        h.append(plt.Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=INK, markeredgewidth=1.1, ms=6, label="on the frontier"))
    if fit:
        h += [plt.Line2D([], [], ls=DIR_FIT_STYLE[d], color=INK2, lw=0.7, label=f"linear fit, {DIR_NAMES[d]}") for d in directions]
    return h


def scatter_directions(ax, frames: dict, x: str, y: str, *, label="model", hollow=None, flagged=None, frontiers=None,
                       logx=False, fit=False, cost_x=False, size=18, connect="line", legend=True, hollow_label=None):
    """One point per model and direction (circle = English to X, triangle = X to English).

    Highlighted models are coloured and labelled; every other model is grey. A thin line joins a model's two points.
    Models in ``flagged`` get a hollow hatched triangle; models in ``hollow`` a white fill; ``frontiers`` (per direction,
    boolean array) adds a dark ring. Returns the long frame of what is plotted."""
    hollow = set(hollow or ())
    flagged = set(flagged or ())
    dirs = list(frames)
    pts = {d: f.set_index(label) for d, f in frames.items()}
    if logx:
        ax.set_xscale("log")
    if connect and len(dirs) == 2:
        a, b = pts[dirs[0]], pts[dirs[1]]
        for m in a.index.intersection(b.index):
            spot = is_spot(m)
            ax.plot([a.loc[m, x], b.loc[m, x]], [a.loc[m, y], b.loc[m, y]], color=color_of(m), lw=0.9 if spot else 0.5,
                    alpha=0.8 if spot else 0.7, zorder=1.5 if spot else 1, solid_capstyle="round")
    rows = []
    for d, f in pts.items():
        ring = np.asarray(frontiers[d], bool) if frontiers and d in frontiers else np.zeros(len(f), bool)
        for (m, r), on in zip(f.iterrows(), ring):
            c, spot, mk = color_of(m), is_spot(m), DIR_MARKERS[d]
            s = size * (1.3 if spot else 1.0)
            if d == "x-en" and m in flagged:
                ax.scatter(r[x], r[y], s=s * 1.5, marker=mk, facecolor="white", edgecolor=c if spot else INK2, hatch="//////", lw=0.9, zorder=4)
            else:
                ax.scatter(r[x], r[y], s=s, marker=mk, facecolor="white" if m in hollow else c, edgecolor=c if m in hollow else "none",
                           lw=0.9, zorder=3 if spot else 2)
            if on:
                ax.scatter(r[x], r[y], s=s * 2.6, marker=mk, facecolor="none", edgecolor=INK, lw=0.8, zorder=5)
            rows.append({label: m, "direction": d, x: r[x], y: r[y], "on_frontier": bool(on), "reproduces_reference": d == "x-en" and m in flagged})
    if fit:
        for d, f in pts.items():
            keep = f[[m not in flagged or d != "x-en" for m in f.index]]
            lx = np.log10(keep[x]) if logx else keep[x]
            k, b0 = np.polyfit(lx, keep[y], 1)
            xs = np.linspace(lx.min(), lx.max(), 50)
            ax.plot(10 ** xs if logx else xs, k * xs + b0, color=INK2, lw=0.7, ls=DIR_FIT_STYLE[d], zorder=1)
    # direct labels on the highlighted models only (at the first direction's point)
    xs_, ys_, labs, cols = [], [], [], []
    first = dirs[0]
    for m, r in pts[first].iterrows():
        if is_spot(m):
            xs_.append(r[x]); ys_.append(r[y]); labs.append(short(m, flagged if first == "x-en" else None)); cols.append(color_of(m))
    if xs_:
        ax.margins(0.12)
        ax.figure.canvas.draw()
        cs.repel(ax, xs_, ys_, labs, cols)
    if cost_x:
        cost_axis(ax)
    if legend:
        key_legend(ax, _direction_handles(dirs, True, hollow_label or ("proxy tokenizer" if hollow else None), bool(flagged) and "x-en" in dirs,
                                          frontiers is not None, fit))
    return pd.DataFrame(rows)


def scatter_models(ax, df, x, y, *, label="model", hollow=None, frontier=None, logx=False, xlabel=None, ylabel=None,
                   fit=False, size=18, flagged=None, cost_x=False, legend=False):
    """Single-direction scatter: one point per model, highlighted models coloured and labelled, the rest grey."""
    d = df.reset_index(drop=True)
    out = scatter_directions(ax, {"en-x": d}, x, y, label=label, hollow=hollow, flagged=flagged, logx=logx, fit=fit, cost_x=cost_x,
                             size=size, connect=None, legend=legend, frontiers={"en-x": np.asarray(frontier, bool)} if frontier is not None else None)
    ax.set_xlabel(xlabel or x)
    ax.set_ylabel(ylabel or y)
    ax.grid(axis="x", visible=False) if False else None
    return out.drop(columns="direction")


def cumulative_lines(ax, curve: pd.DataFrame, *, vline=None, vline_label=None, xlabel="languages added (most resourced first)",
                     ylabel="", percent=False, flagged=None, value_fmt="{:.2f}", shade_until=None, others_label="other models", spot=None):
    """One line per column of ``curve`` (index = N): highlighted models coloured and labelled at the line end, the rest
    thin grey with one summary label."""
    cols = list(curve.columns)
    cmap_ = dict(spot) if spot else {m: color_of(m) for m in cols if is_spot(m)}
    spot = [m for m in cols if m in cmap_]
    rest = [m for m in cols if m not in cmap_]
    for m in rest:
        ax.plot(curve.index, curve[m], color=CONTEXT, lw=0.9, zorder=1)
    for m in spot:
        ax.plot(curve.index, curve[m], color=cmap_[m], lw=1.6, zorder=3)
        ax.scatter(curve.index[-1], curve[m].iloc[-1], s=14, color=cmap_[m], zorder=4)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xlim(curve.index.min(), curve.index.max())
    ax.grid(axis="x", visible=False)
    if shade_until:
        ax.axvspan(curve.index.min(), shade_until, color=cs.ROWSHADE, zorder=0, lw=0)
        ax.text(shade_until + 1, ax.get_ylim()[0], f"fewer than {shade_until} languages: noisy", fontsize=5.6, color=MUTED, va="bottom", ha="left")
    if vline is not None:
        ax.axvline(vline, color=cs.CONTEXT, lw=0.8, zorder=0)
        if vline_label:
            ax.text(vline + 2, ax.get_ylim()[1], vline_label, va="top", ha="left", fontsize=5.8, color=INK2)
    if percent:
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(100 if curve.max().max() > 1.5 else 1, decimals=0))
    scale = 100 if (percent and curve.max().max() <= 1.5) else 1
    last = curve.ffill().iloc[-1]
    fmt = (lambda v: f"{v * scale:.0f}%") if percent else (lambda v: value_fmt.format(v))
    items = [(f"{short(m, flagged)} {fmt(last[m])}", cmap_[m], last[m]) for m in spot]
    if rest:
        items.append((f"{others_label} (n={len(rest)}), median {fmt(last[rest].median())}", MUTED, float(last[rest].median())))
    lo, hi = ax.get_ylim()
    ys_lab = cs.spread([i[2] for i in items], gap=(hi - lo) * 0.055, lo=lo, hi=hi)
    xr = curve.index.max()
    for (txt, c, _), yl in zip(items, ys_lab):
        ax.text(xr + (xr - curve.index.min()) * 0.012, yl, txt, va="center", fontsize=6.0, color=c, clip_on=False)
    ax.margins(x=0)


def strip_box(ax, wide: pd.DataFrame, *, order=None, xlabel="", percent=True, flagged=None, show_mean=False):
    """Distribution over languages per model: dots (grey, coloured for highlighted models), box = middle half, bar = median;
    with ``show_mean`` also a white diamond at the mean, and the mean is printed next to the median on the right."""
    order = list(order) if order is not None else list(wide.median().sort_values(ascending=False).index)
    rng = np.random.default_rng(0)
    for i, m in enumerate(order):
        v = wide[m].dropna().to_numpy()
        y = len(order) - 1 - i
        c = color_of(m)
        ax.scatter(v, y + rng.uniform(-0.28, 0.28, len(v)), s=5, color=c, alpha=0.8 if is_spot(m) else 0.9, linewidths=0, zorder=2)
        q1, md, q3 = np.quantile(v, [0.25, 0.5, 0.75])
        ax.add_patch(plt.Rectangle((q1, y - 0.32), q3 - q1, 0.64, fill=False, ec=INK2, lw=0.6, zorder=3))
        ax.plot([md, md], [y - 0.32, y + 0.32], color=INK, lw=1.4, zorder=4)
        fmt = (lambda x: f"{x:.0%}") if percent else (lambda x: f"{x:.2f}")
        ax.text(1.0, y, fmt(md), transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=5.8, color=INK2)
        if show_mean:
            mn = float(np.mean(v))
            ax.scatter([mn], [y], marker="D", s=16, facecolor="white", edgecolor=INK, linewidths=0.8, zorder=5)
            ax.text(1.055, y, fmt(mn), transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=5.8, color=INK2)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([short(m, flagged) for m in order[::-1]])
    ax.tick_params(axis="y", length=0)
    for lab, m in zip(ax.get_yticklabels(), order[::-1]):
        if is_spot(m):
            lab.set_color(color_of(m)); lab.set_fontweight("semibold")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel)
    if percent:
        ax.xaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlim(-0.02, 1.02)
    ax.text(1.0, len(order) - 0.45, "median", transform=ax.get_yaxis_transform(), ha="left", va="bottom", fontsize=5.8, color=MUTED)
    if show_mean:
        ax.text(1.055, len(order) - 0.45, "mean", transform=ax.get_yaxis_transform(), ha="left", va="bottom", fontsize=5.8, color=MUTED)


def heatmap(ax, mat: pd.DataFrame, *, vmin=None, vmax=None, cbar_label="", annotate=True, fmt="{:.0f}"):
    """Sequential light-to-dark blue; the value in each cell (white text on the dark half, ink on the light half)."""
    im = ax.imshow(mat.to_numpy(), aspect="auto", cmap=cs.SEQ_CMAP, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(mat.shape[1]))
    ax.set_xticklabels(mat.columns, rotation=55, ha="right", fontsize=5.8)
    ax.set_yticks(range(mat.shape[0]))
    ax.set_yticklabels([short(m) for m in mat.index], fontsize=6.2)
    ax.tick_params(length=0)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    if annotate:
        lo, hi = im.get_clim()
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v = mat.iat[i, j]
                if pd.notna(v):
                    ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=4.8, color="white" if (v - lo) / (hi - lo + 1e-9) >= 0.5 else INK)
    cb = ax.figure.colorbar(im, ax=ax, fraction=0.025, pad=0.015)
    cb.set_label(cbar_label)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=6)
    return im


def hbar(ax, s: pd.Series, *, xlabel="", fmt="{:.1f}"):
    s = s.sort_values()
    ax.barh([short(m) for m in s.index], s.values, color=[color_of(m) for m in s.index], height=0.65)
    for i, v in enumerate(s.values):
        ax.text(v, i, " " + fmt.format(v), va="center", fontsize=5.8, color=INK2)
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
