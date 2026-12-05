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
               (18, 0, "left", "center"), (-18, 0, "right", "center"), (0, 18, "center", "bottom"), (0, -18, "center", "top"),
               (20, 14, "left", "bottom"), (-20, 14, "right", "bottom"), (20, -14, "left", "top"), (-20, -14, "right", "top"),
               (32, 0, "left", "center"), (-32, 0, "right", "center"), (0, 30, "center", "bottom"), (0, -30, "center", "top"),
               (34, 22, "left", "bottom"), (-34, 22, "right", "bottom"), (34, -22, "left", "top"), (-34, -22, "right", "top")]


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
        far = np.hypot(dx, dy) > 16                      # displaced labels get a thin leader line back to their point
        t = ax.annotate(labels[i], (xs[i], ys[i]), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=size,
                        color=INK, arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6, shrinkA=0, shrinkB=3) if far else None)
        placed.append(t.get_window_extent(r))


# ---------------------------------------------------------------- chart types
def scatter_models(ax, df, x, y, *, label="model", hollow=None, frontier=None, logx=False, xlabel=None, ylabel=None,
                   fit=False, label_all=True, size=90, flagged=None, cost_x=False):
    """One point per model (a single direction): brand colour per lab, labels with leader lines, and a zoom inset for a
    crowded cluster. Implemented with :func:`scatter_directions`."""
    d = df.reset_index(drop=True)
    scatter_directions(ax, {"en-x": d}, x, y, label=label, hollow=hollow, flagged=flagged, logx=logx, fit=fit, cost_x=cost_x,
                       size=size, connect=None, frontiers={"en-x": np.asarray(frontier, bool)} if frontier is not None else None)
    ax.set_xlabel(xlabel or x)
    ax.set_ylabel(ylabel or y)


DIR_MARKERS = {"en-x": "o", "x-en": "^"}
DIR_NAMES = {"en-x": "English to X", "x-en": "X to English"}
DIR_FIT_STYLE = {"en-x": (0, (1, 2)), "x-en": "dashdot"}
DIR_FRONTIER_STYLE = {"en-x": "--", "x-en": (0, (3, 1, 1, 1))}


def _draw_points(ax, pts, x, y, frontiers, hollow, size, box=None):
    """Draw the markers of every direction (only those inside ``box`` = (x0, x1, y0, y1) when given)."""
    for d, f in pts.items():
        ring = np.asarray(frontiers[d], bool) if frontiers and d in frontiers else np.zeros(len(f), bool)
        for (m, r), on in zip(f.iterrows(), ring):
            if box and not (box[0] <= r[x] <= box[1] and box[2] <= r[y] <= box[3]):
                continue
            c = color_of(m)
            ax.scatter(r[x], r[y], s=size * (1.5 if on else 1.0), marker=DIR_MARKERS[d], facecolor="white" if m in hollow else c,
                       edgecolor="#000000" if on else c, linewidth=2.2 if on else (2 if m in hollow else 1.0), zorder=3)


def scatter_directions(ax, frames: dict, x: str, y: str, *, label="model", hollow=None, flagged=None, frontiers=None,
                       logx=False, fit=False, cost_x=False, size=75, connect="arrow", label_both=False, label_far=0.10,
                       zoom=True):
    """Scatter with both directions in one plot. ``frames`` maps a direction (``en-x`` or ``x-en``) to a frame with one
    row per model. Symbol = direction (circle: English to X, triangle: X to English); colour = lab. ``connect`` joins a
    model's two points with an arrow from the circle to the triangle (``"arrow"``), a plain line (``"line"``) or nothing.
    ``hollow``: models drawn with an unfilled marker (e.g. proxy tokenizers). ``frontiers``: per direction, a boolean array
    marking models on the frontier, drawn with a black ring. Every English-to-X point is labelled; an X-to-English point
    only when flagged, or (``label_both``) when it is far from its partner. When six or more labelled points are crowded
    together, they are labelled in a zoom inset placed in the emptiest corner (``zoom=False`` disables it)."""
    hollow = set(hollow or [])
    pts = {d: f.set_index(label) for d, f in frames.items()}
    first = list(pts)[0]
    if connect and len(pts) == 2:
        (d1, f1), (d2, f2) = pts.items()
        for m in f1.index.intersection(f2.index):
            c = color_of(m)
            if connect == "arrow":
                ax.annotate("", xy=(f2.loc[m, x], f2.loc[m, y]), xytext=(f1.loc[m, x], f1.loc[m, y]), zorder=1,
                            arrowprops=dict(arrowstyle="-|>", color=c, alpha=0.45, lw=1.0, shrinkA=6, shrinkB=7, mutation_scale=9))
            else:
                ax.plot([f1.loc[m, x], f2.loc[m, x]], [f1.loc[m, y], f2.loc[m, y]], color=c, lw=1.0, alpha=0.35, zorder=1)
    _draw_points(ax, pts, x, y, frontiers, hollow, size)
    for d, f in pts.items():
        if fit and len(f) > 2:
            X = np.log10(f[x]) if logx else f[x]
            b, a0 = np.polyfit(X, f[y], 1)
            xs = np.linspace(X.min(), X.max(), 50)
            ax.plot(10 ** xs if logx else xs, a0 + b * xs, ls=DIR_FIT_STYLE[d], lw=1.3, color=MUTE, zorder=1)
    if logx:
        ax.set_xscale("log")
    ax.margins(0.12)
    ax.figure.canvas.draw()                                      # axes limits are final: decide which points get a label
    width = ax.get_window_extent().width
    cand = []                                                    # (x, y, text, model, direction) of points to label
    for d, f in pts.items():
        other = [g for e, g in pts.items() if e != d]
        for m, r in f.iterrows():
            show = d == first
            if not show:
                show = flagged is not None and m in flagged
                if label_both and other and m in other[0].index:
                    p1 = ax.transData.transform([r[x], r[y]])
                    p2 = ax.transData.transform([other[0].loc[m, x], other[0].loc[m, y]])
                    show = show or np.hypot(*(p1 - p2)) > label_far * width
            if show:
                cand.append((r[x], r[y], short(m, flagged) if d != first else short(m), m, d))

    # crowded cluster of labelled points -> zoom inset
    in_cluster = np.zeros(len(cand), bool)
    if zoom and len(cand) >= 6:
        px = ax.transData.transform(np.array([[c[0], c[1]] for c in cand]))
        near = (np.hypot(px[:, None, 0] - px[None, :, 0], px[:, None, 1] - px[None, :, 1]) < 0.06 * width).sum(axis=1) - 1
        in_cluster = near >= 3
        if in_cluster.sum() < 6:
            in_cluster[:] = False
    if in_cluster.any():
        cx = np.array([c[0] for c, k in zip(cand, in_cluster) if k]); cy = np.array([c[1] for c, k in zip(cand, in_cluster) if k])
        lx = np.log10(cx) if logx else cx
        px_pad, py_pad = 0.25 * max(np.ptp(lx), 1e-9), 0.35 * max(np.ptp(cy), 1e-9)
        x0, x1 = lx.min() - px_pad, lx.max() + px_pad
        y0, y1 = cy.min() - py_pad, cy.max() + py_pad
        if logx:
            x0, x1 = 10 ** x0, 10 ** x1
        # an inset size and corner with nothing underneath (largest first); else the least crowded smallest one
        rects = {"ll": (0.11, 0.08), "lr": (0.58, 0.08), "ul": (0.11, 0.54), "ur": (0.58, 0.54)}
        axpts = ax.transAxes.inverted().transform(ax.transData.transform(
            np.array([[r[x], r[y]] for f in pts.values() for _, r in f.iterrows()])))

        def crowd(k, w, h):
            ox, oy = rects[k][0] if k[1] == "l" else 0.96 - w, rects[k][1] if k[0] == "l" else 0.94 - h
            pad = 0.03
            return ((axpts[:, 0] > ox - pad) & (axpts[:, 0] < ox + w + pad) & (axpts[:, 1] > oy - pad) & (axpts[:, 1] < oy + h + pad)).sum(), ox, oy

        choice = None
        for (w, h) in ((0.38, 0.40), (0.32, 0.34)):
            for k in rects:
                n, ox, oy = crowd(k, w, h)
                if n == 0:
                    choice = (w, h, ox, oy)
                    break
            if choice:
                break
        if choice is None:                                       # no free corner of a readable size: label in place instead
            in_cluster[:] = False
        else:
            iw, ih, ix, iy = choice
            ins = ax.inset_axes([ix, iy, iw, ih], zorder=6)
            ins.set_facecolor("white")
            if logx:
                ins.set_xscale("log")
            ins.set_xlim(x0, x1)
            ins.set_ylim(y0, y1)
            _draw_points(ins, pts, x, y, frontiers, hollow, size * 0.8, box=(x0, x1, y0, y1))
            ins.grid(color=PAL.GRID_X, lw=0.5)
            ins.tick_params(labelsize=7, length=2)
            for sp in ins.spines.values():
                sp.set_visible(True); sp.set_color("#999999")
            ins.figure.canvas.draw()
            sel = [c for c, kk in zip(cand, in_cluster) if kk]
            label_points(ins, np.array([c[0] for c in sel]), np.array([c[1] for c in sel]), [c[2] for c in sel], size=7.5)
            if cost_x:
                cost_axis(ins)
            _, conns = ax.indicate_inset_zoom(ins, edgecolor="#999999", alpha=0.9)
            for c in conns:                                          # keep only the outline box, not the long connector lines
                c.set_visible(False)
    rest = [c for c, kk in zip(cand, in_cluster) if not kk]
    if rest:
        label_points(ax, np.array([c[0] for c in rest]), np.array([c[1] for c in rest]), [c[2] for c in rest], size=8)
    if cost_x:
        cost_axis(ax)


def direction_legends(ax, models, directions=("en-x", "x-en"), hollow_label=None, fit=False, frontier=False):
    """Two stacked legends outside the axes: colour = lab, symbol = direction (plus optional line/hollow keys)."""
    present = {lab_of(m) for m in models}
    labs = [l for l in list(LAB_COLORS) + ["other"] if l in present]
    h1 = [plt.Line2D([], [], marker="o", ls="", color=LAB_COLORS.get(l, PAL.MUTE), label=LAB_NAMES[l]) for l in labs]
    l1 = ax.legend(handles=h1, title="Lab (colour)", loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8.5, title_fontsize=9)
    ax.add_artist(l1)
    h2 = [plt.Line2D([], [], marker=DIR_MARKERS[d], ls="", color=INK, label=DIR_NAMES[d]) for d in directions]
    if hollow_label:
        h2.append(plt.Line2D([], [], marker="o", ls="", markerfacecolor="white", color=INK, label=hollow_label))
    if frontier:
        h2.append(plt.Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor="#000000", markeredgewidth=2, color="#000000",
                             label="black ring: on the frontier\n(no model better on both axes)"))
    h2.append(plt.Line2D([], [], marker=r"$\rightarrow$", ls="", color=MUTE, markersize=12, label="arrow: from circle to triangle"))
    if fit:
        h2 += [plt.Line2D([], [], ls=DIR_FIT_STYLE[d], color=MUTE, label=f"linear fit, {DIR_NAMES[d]}") for d in directions]
    ax.legend(handles=h2, title="Direction (symbol)", loc="upper left", bbox_to_anchor=(1.01, 0.52), fontsize=8.5, title_fontsize=9)


def cumulative_lines(ax, curve: pd.DataFrame, *, vline=None, vline_label=None, xlabel="Number of languages in the set",
                     ylabel="", percent=False, right_labels=True, lw=1.8, flagged=None, value_fmt="{:.2f}", shade_until=None):
    """One line per column of ``curve`` (index = N). Lines are labelled at the right end and packed to avoid overlap."""
    cols = list(curve.columns)
    styles = line_styles(cols)
    for m in cols:
        ax.plot(curve.index, curve[m], color=color_of(m), lw=lw, ls=styles[m], alpha=0.95, solid_joinstyle="round")
    if shade_until:
        ax.axvspan(curve.index.min(), shade_until, color="#f2f2f2", zorder=0)
        ax.text(shade_until, ax.get_ylim()[0], f" fewer than {shade_until} languages: noisy", fontsize=7.5, color=MUTE, va="bottom", ha="left")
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
            ax.annotate(f"{short(m, flagged)} " + (f"{v * (100 if curve.max().max() <= 1.5 else 1):.1f}" if percent else value_fmt.format(v)), xy=(xr, v), xytext=(xr + (xr - curve.index.min()) * 0.035, y),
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
        ax.scatter(v, y + rng.uniform(-0.28, 0.28, len(v)), s=11, color=c, alpha=0.6, linewidths=0, zorder=2)
        q1, md, q3 = np.quantile(v, [0.25, 0.5, 0.75])
        ax.add_patch(plt.Rectangle((q1, y - 0.32), q3 - q1, 0.64, fill=False, ec=INK, lw=1.0, zorder=3))
        ax.plot([md, md], [y - 0.32, y + 0.32], color=INK, lw=2.5, zorder=4)
        ax.text(1.0, y, f"{md:.0%}" if percent else f"{md:.2f}", transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([short(m, flagged) for m in order[::-1]])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel)
    if percent:
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlim(-0.02, 1.02)
    ax.text(1.0, len(order) - 0.35, "median", transform=ax.get_yaxis_transform(), ha="left", va="bottom", fontsize=8, color=MUTE)


def heatmap(ax, mat: pd.DataFrame, *, vmin=None, vmax=None, cmap="viridis", cbar_label="", annotate=True, fmt="{:.0f}"):
    """Heatmap with the value written in every cell (dark text on light cells, white on dark)."""
    im = ax.imshow(mat.to_numpy(), aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(mat.shape[1]))
    ax.set_xticklabels(mat.columns, rotation=50, ha="right", fontsize=8)
    ax.set_yticks(range(mat.shape[0]))
    ax.set_yticklabels([short(m) for m in mat.index], fontsize=8.5)
    ax.grid(False)
    if annotate:
        lo, hi = im.get_clim()
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v = mat.iat[i, j]
                if pd.notna(v):
                    dark = (v - lo) / (hi - lo + 1e-9) < 0.55
                    ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=6.5, color="white" if dark else "#222222")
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
