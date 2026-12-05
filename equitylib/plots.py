"""Matplotlib helpers shared by the analysis modules. Style: white surface, recessive grid, one colour per lab
(categorical palette slots 1-5 of a validated reference palette), grey for everything else, direct labels."""
from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import palette as PAL  # noqa: E402
from .palette import BLUE, BROWN, INK, MUTE, TEXT, color_of, lab_of, line_styles  # noqa: E402,F401

GRID, AXIS, LAB_COLORS, LAB_NAMES = PAL.GRID_Y, PAL.AXIS, PAL.LAB_COLORS, PAL.LAB_NAMES


DAGGER = "\u2020"


def short(model: str, flagged=None) -> str:
    """Display name; a dagger marks models in ``flagged`` (for example those that reproduce the English references)."""
    return model.split("/")[-1] + (DAGGER if flagged is not None and model in flagged else "")


def dagger_note(fig, text="\u2020 reproduces the English reference verbatim in its X to English output (recall), so its X to English scores are not comparable"):
    fig.text(0.01, -0.01, text, fontsize=8, color=TEXT, ha="left", va="top")


def style() -> None:
    """Match token-cost-equity: Arial (DejaVu Sans fallback), 12.5 pt bold left titles, light grey grids, no tick marks."""
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 10, "text.color": INK,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK, "axes.labelsize": 10, "xtick.color": TEXT, "ytick.color": TEXT,
        "xtick.major.size": 0, "ytick.major.size": 0, "axes.spines.top": False, "axes.spines.right": False,
        "axes.axisbelow": True, "axes.titlesize": 12.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "legend.frameon": False, "lines.linewidth": 1.6,
    })


style()


def new_axes(figsize=(9.5, 6.0)):
    fig, ax = plt.subplots(figsize=figsize)
    ax.grid(axis="y", color=PAL.GRID_Y, linewidth=1.0, alpha=0.8)
    ax.grid(axis="x", color=PAL.GRID_X, linewidth=0.6, alpha=0.8)
    return fig, ax


def lab_legend(ax, models, loc=None, **kw):
    """Legend of the labs present among ``models``, in the labs' brand colours, placed outside the axes (``loc`` is
    accepted for compatibility and ignored: inside placement kept colliding with points)."""
    present = {lab_of(m) for m in models}
    labs = [l for l in list(LAB_COLORS) + ["other"] if l in present]          # palette order, not data order
    handles = [plt.Line2D([], [], marker="o", ls="", color=LAB_COLORS.get(l, PAL.MUTE), label=LAB_NAMES[l]) for l in labs]
    return ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.5), **kw)


def cost_axis(ax, axis="x", lo=None, hi=None):
    """Log-scaled USD axis with readable dollar ticks (instead of powers of ten)."""
    import matplotlib.ticker as mt
    a = ax.xaxis if axis == "x" else ax.yaxis
    lim = ax.get_xlim() if axis == "x" else ax.get_ylim()
    lo, hi = lo or lim[0], hi or lim[1]
    nice = [v for v in (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1, 1.5, 2, 3, 4, 5, 7, 10, 15, 20) if lo <= v <= hi]
    if len(nice) > 6:                                        # keep at most about five labels
        nice = nice[::-(-len(nice) // 5)]
    a.set_major_locator(mt.FixedLocator(nice))
    a.set_major_formatter(mt.FuncFormatter(lambda v, _: f"${v:g}"))
    a.set_minor_locator(mt.NullLocator())


def save(fig, path: str | Path, dpi: int = 200) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------- label placement
_CANDIDATES = [(8, 0, "left", "center"), (-8, 0, "right", "center"), (0, 9, "center", "bottom"), (0, -9, "center", "top"),
               (8, 8, "left", "bottom"), (-8, 8, "right", "bottom"), (8, -8, "left", "top"), (-8, -8, "right", "top"),
               (16, 0, "left", "center"), (-16, 0, "right", "center"), (0, 18, "center", "bottom"), (0, -18, "center", "top")]


def _overlap(a, b) -> float:
    w = min(a.x1, b.x1) - max(a.x0, b.x0)
    h = min(a.y1, b.y1) - max(a.y0, b.y0)
    return max(w, 0) * max(h, 0)


def label_points(ax, xs, ys, labels, priority=None, size=9, colors=None):
    """Annotate points, choosing for each label the offset that overlaps least with markers and earlier labels."""
    fig = ax.figure
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    pts = ax.transData.transform(np.column_stack([xs, ys]))
    marker = [matplotlib.transforms.Bbox([[x - 7, y - 7], [x + 7, y + 7]]) for x, y in pts]
    placed = []
    order = np.argsort(-np.asarray(priority)) if priority is not None else range(len(labels))
    axbox = ax.get_window_extent(r)
    for i in order:
        best, best_cost = None, None
        for dx, dy, ha, va in _CANDIDATES:
            t = ax.annotate(labels[i], (xs[i], ys[i]), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                            fontsize=size, color=INK)
            bb = t.get_window_extent(r)
            cost = sum(_overlap(bb, p) for p in placed) + sum(_overlap(bb, m) for j, m in enumerate(marker) if j != i) * 2
            if bb.x0 < axbox.x0 or bb.x1 > axbox.x1 or bb.y0 < axbox.y0 or bb.y1 > axbox.y1:
                cost += 1e6
            t.remove()
            if best_cost is None or cost < best_cost:
                best, best_cost = (dx, dy, ha, va), cost
            if cost == 0:
                break
        dx, dy, ha, va = best
        t = ax.annotate(labels[i], (xs[i], ys[i]), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=size,
                        color=INK)
        placed.append(t.get_window_extent(r))


# ---------------------------------------------------------------- chart types
def scatter_models(ax, df, x, y, *, label="model", hollow=None, frontier=None, logx=False, xlabel=None, ylabel=None,
                   fit=False, label_all=True, size=90, flagged=None, cost_x=False):
    """Scatter with one point per model, coloured by lab; ``hollow`` marks proxies; ``frontier`` draws a dashed front."""
    d = df.reset_index(drop=True)
    hollow = np.zeros(len(d), bool) if hollow is None else np.asarray(hollow, bool)
    for i, r in d.iterrows():
        c = color_of(r[label])
        ax.scatter(r[x], r[y], s=size, facecolor="white" if hollow[i] else c, edgecolor=c, linewidth=2 if hollow[i] else 1.2,
                   zorder=3)
    if frontier is not None:
        f = d[np.asarray(frontier, bool)].sort_values(x)
        if len(f) > 1:
            ax.plot(f[x], f[y], ls="--", lw=1.4, color=MUTE, zorder=2)
    if fit and len(d) > 2:
        X = np.log10(d[x]) if logx else d[x]
        b, a = np.polyfit(X, d[y], 1)
        xs = np.linspace(X.min(), X.max(), 50)
        ax.plot(10 ** xs if logx else xs, a + b * xs, ls=":", lw=1.4, color=MUTE, zorder=1)
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel or x)
    ax.set_ylabel(ylabel or y)
    if label_all:
        ax.margins(0.12)
        pr = (np.asarray(frontier, bool).astype(int) if frontier is not None else None)
        label_points(ax, d[x].to_numpy(), d[y].to_numpy(), [short(m, flagged) for m in d[label]], priority=pr)
    if cost_x:
        cost_axis(ax)


def cumulative_lines(ax, curve: pd.DataFrame, *, vline=None, vline_label=None, xlabel="Number of languages in the set",
                     ylabel="", percent=False, right_labels=True, lw=1.8, flagged=None):
    """One line per column of ``curve`` (index = N). Lines are labelled at the right end and packed to avoid overlap."""
    cols = list(curve.columns)
    styles = line_styles(cols)
    for m in cols:
        ax.plot(curve.index, curve[m], color=color_of(m), lw=lw, ls=styles[m], alpha=0.95, solid_joinstyle="round")
    if vline is not None:
        ax.axvline(vline, color=MUTE, ls="--", lw=1.2)
        if vline_label:
            ax.text(vline + 2, ax.get_ylim()[1], vline_label, va="top", ha="left", fontsize=8.5, color=MUTE)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xlim(curve.index.min(), curve.index.max())
    if percent:
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(100 if curve.max().max() > 1.5 else 1))
    if right_labels:
        last = curve.ffill().iloc[-1].sort_values()
        lo, hi = ax.get_ylim()
        gap = (hi - lo) * 0.036
        ys, prev = [], -np.inf
        for v in last.values:
            y = max(v, prev + gap)
            ys.append(y)
            prev = y
        shift = max(0, ys[-1] - hi)
        ys = [y - shift for y in ys]
        xr = curve.index.max()
        for (m, v), y in zip(last.items(), ys):
            ax.annotate(f"{short(m, flagged)} {v * (100 if percent and curve.max().max() <= 1.5 else 1):.1f}"
                        if percent else f"{short(m, flagged)} {v:.2f}", xy=(xr, v), xytext=(xr + (xr - curve.index.min()) * 0.035, y),
                        textcoords="data", fontsize=8.5, va="center", color=INK, annotation_clip=False,
                        arrowprops=dict(arrowstyle="-", color=color_of(m), lw=0.8, relpos=(0, 0.5), shrinkA=0, shrinkB=2))


def strip_box(ax, wide: pd.DataFrame, *, order=None, xlabel="", percent=True, flagged=None):
    """Distribution over languages per model: jittered dots, box = middle half, thick tick = median."""
    order = list(order) if order is not None else list(wide.median().sort_values(ascending=False).index)
    rng = np.random.default_rng(0)
    for i, m in enumerate(order):
        v = wide[m].dropna().to_numpy()
        y = len(order) - 1 - i
        c = color_of(m)
        ax.scatter(v, y + rng.uniform(-0.28, 0.28, len(v)), s=9, color=c, alpha=0.45, linewidths=0, zorder=2)
        q1, md, q3 = np.quantile(v, [0.25, 0.5, 0.75])
        ax.add_patch(plt.Rectangle((q1, y - 0.32), q3 - q1, 0.64, fill=False, ec=INK, lw=1.0, zorder=3))
        ax.plot([md, md], [y - 0.32, y + 0.32], color=INK, lw=2.5, zorder=4)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([short(m, flagged) for m in order[::-1]])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel)
    if percent:
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlim(-0.02, 1.02)


def heatmap(ax, mat: pd.DataFrame, *, vmin=None, vmax=None, cmap="viridis", cbar_label=""):
    im = ax.imshow(mat.to_numpy(), aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(mat.shape[1]))
    ax.set_xticklabels(mat.columns, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(mat.shape[0]))
    ax.set_yticklabels([short(m) for m in mat.index], fontsize=8.5)
    ax.grid(False)
    cb = ax.figure.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label(cbar_label)
    return im


def hbar(ax, s: pd.Series, *, xlabel="", fmt="{:.1f}", color_fn=color_of):
    s = s.sort_values()
    ax.barh([short(m) for m in s.index], s.values, color=[color_fn(m) for m in s.index], height=0.65)
    for i, v in enumerate(s.values):
        ax.text(v, i, " " + fmt.format(v), va="center", fontsize=8.5, color=INK)
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)
