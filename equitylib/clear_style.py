# Vendored unchanged from https://github.com/ms0017/clear_figure_style_guide (clear_style/__init__.py, commit eedb704af656d09b9536241c30a9b2e4f9ce590c).
# That repository has no licence file; check with its owner before redistributing. Kept in one file so a refresh is a copy.
"""Figure style for the State of Multilinguality report.

    import clear_style as cs
    cs.apply()                                   # once, before any plotting
    fig, ax = plt.subplots(figsize=(cs.DOUBLE, 3.2))
    ...                                          # draw with the colours below
    cs.frame(fig, "The finding, as a sentence", "What the figure shows, descriptively")
    cs.save(fig, "out/my_figure", data=df)       # .pdf .svg .png (300 dpi) + .csv

The settings here are taken unchanged from the scripts that drew the report's performance figures
(flores_gmmlu_eval: scripts/flagship_figures.py `style()` overlaid by scripts/sotm_figures.py `style()`,
`frame()` and `build()`). With the same font and library versions, the output is pixel-identical.
"""

from __future__ import annotations

import textwrap
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

__all__ = [
    "SINGLE", "DOUBLE", "FONT", "INK", "INK2", "MUTED", "CONTEXT", "GRIDC", "NEUTRAL", "ROWSHADE", "AXISC",
    "UP", "DOWN", "SEQ", "SEQ_CMAP", "DIV", "DIV_CMAP", "JOSHI_RAMP", "CATEGORICAL", "MODEL_COLOURS",
    "apply", "frame", "save", "spread", "repel", "tint", "spot_legend", "flagged_marker",
]

# ------------------------------------------------------------------ sizes

SINGLE, DOUBLE = 3.5, 7.2  # figure widths in inches; the report includes figures at \textwidth

# ------------------------------------------------------------------ font

# The report's figures are set in Segoe UI. It is listed first so that every machine that has it uses it.
# The rest is the fallback order used by the report scripts; a fallback changes the look (see check_setup.py).
FONT = "Segoe UI"
FONT_STACK = [FONT, "Inter", "Helvetica Neue", "Arial", "DejaVu Sans"]

# ------------------------------------------------------------------ colours

INK, INK2, MUTED = "#191919", "#4B5563", "#6B7280"  # text: primary, secondary (labels), tertiary (ticks, notes)
CONTEXT, GRIDC, NEUTRAL, ROWSHADE = "#C9CDD3", "#E6E8EB", "#EFEFEF", "#F4F6F8"  # grey marks, grid, mid, bands
AXISC = "#C9CDD3"  # axis baseline
UP, DOWN = "#1757ac", "#c62f30"  # polarity: gain / loss

# Sequential (counts, ordered levels): light to dark blue.
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SEQ_CMAP = mcolors.LinearSegmentedColormap.from_list("seq", SEQ)

# Diverging (signed differences): red (below) - neutral grey (zero) - blue (above). Centre it on zero.
DIV = ["#a3202a", "#ec4647", "#f6b3b3", NEUTRAL, "#9dc8f7", "#257de0", "#0e3d7e"]
DIV_CMAP = mcolors.LinearSegmentedColormap.from_list("div", DIV)

# Joshi et al. (2020) resource classes 0 (left behind) to 5 (winners); "unknown" is grey.
JOSHI_RAMP = {
    "0": "#84b9f3",
    "1": "#519ced",
    "2": "#257de0",
    "3": "#1b64be",
    "4": "#0f4a96",
    "5": "#0e3d7e",
    "unknown": CONTEXT,
}

# Unordered categories, in this order (adjacent pairs are distinguishable for colour-blind readers).
CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]

# Colour follows the model in every figure of the report. Every other model is drawn in CONTEXT grey.
# Claude Opus 5.5's pink is only ever shown next to Claude Fable 5.2's blue (it is hard to tell apart from the
# aqua and orange). Add a model here, not in a chapter script, so that all chapters agree.
MODEL_COLOURS = {
    "anthropic/claude-fable-5.2": "#257de0",
    "google/gemini-4-carbon": "#00b894",
    "cohere/command-a-plus": "#f47230",
    "anthropic/claude-opus-5.5": "#ee7fac",
}

# ------------------------------------------------------------------ rcParams

_RC = {
    # base (flagship_figures.style)
    "font.family": "sans-serif",
    "font.sans-serif": FONT_STACK,
    "font.size": 7.5,
    "axes.titlesize": 8.5,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.labelsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#4B5563",
    "axes.linewidth": 0.6,
    "axes.grid": True,
    "grid.color": "#E5E7EB",
    "grid.linewidth": 0.5,
    "axes.axisbelow": True,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "legend.fontsize": 6.5,
    "legend.frameon": False,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
}
_RC.update(
    {
        # report overlay (sotm_figures.style)
        "font.sans-serif": FONT_STACK,
        "font.size": 7.2,
        "text.color": INK,
        "axes.titlesize": 7.8,
        "axes.titleweight": "semibold",
        "axes.titlepad": 8,
        "axes.labelcolor": INK2,
        "axes.labelsize": 7,
        "axes.edgecolor": AXISC,
        "axes.linewidth": 0.7,
        "axes.spines.left": False,
        "grid.color": GRIDC,
        "grid.linewidth": 0.6,
        "xtick.color": INK2,
        "ytick.color": MUTED,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.minor.size": 0,
        "ytick.minor.size": 0,
        "xtick.major.pad": 4,
        "ytick.major.pad": 4,
        "xtick.labelsize": 6.6,
        "ytick.labelsize": 6.6,
        "legend.fontsize": 6.4,
        "hatch.linewidth": 0.6,
        "lines.solid_capstyle": "round",
        "savefig.pad_inches": 0.12,
    }
)
RC = dict(_RC)  # read-only view for clear.mplstyle and tests


def font_in_use() -> str:
    """Name of the font matplotlib will actually use with the report settings."""
    with plt.rc_context(_RC):
        path = font_manager.findfont(font_manager.FontProperties(family=["sans-serif"]), fallback_to_default=True)
    return font_manager.get_font(path).family_name


def apply(strict: bool = False) -> None:
    """Reset matplotlib to its defaults and apply the report style. Call once before plotting.

    Warns (or raises, with strict=True) when Segoe UI is not installed, because the figures will then not match.
    """
    plt.rcdefaults()
    plt.rcParams.update(_RC)
    used = font_in_use()
    if used != FONT:
        msg = (f"clear_style: '{FONT}' is not installed; figures will use '{used}' and will not match the report. "
               "See README.md, 'Font'.")
        if strict:
            raise RuntimeError(msg)
        warnings.warn(msg, stacklevel=2)


# ------------------------------------------------------------------ title block and export


def _renderer(fig: Figure):
    return fig.canvas.get_renderer()  # type: ignore[attr-defined]  # Agg canvas


SHOW_HEADLINE = False   # the report puts the finding in the caption; figures carry only the descriptive subtitle


def frame(fig: Figure, headline: str, subtitle: str, source: str = "") -> None:
    """Draw the title block above the plot, aligned with the left edge of everything drawn so far.

    headline  the finding, as a sentence (semibold 11.5 pt, INK)
    subtitle  what the figure shows, descriptively (7.8 pt, INK2)
    source    optional line under the plot (6.4 pt, MUTED). The report's figures have none: leave it empty.

    Call it last, after every axis, label and legend is in place, and before `save`.
    """
    fig.canvas.draw()
    box = fig.get_tightbbox(_renderer(fig))
    w, h = fig.get_size_inches()
    x0 = box.x0 / w
    chars = max(30, int((box.x1 - box.x0) * 11))
    sub = textwrap.fill(subtitle, int(chars * 1.35))
    t = fig.text(x0, (box.y1 + 0.16) / h, sub, fontsize=7.8, color=INK2, ha="left", va="bottom", linespacing=1.3)
    sub_h = t.get_window_extent(_renderer(fig)).height / fig.dpi
    if SHOW_HEADLINE and headline:
        fig.text(x0, (box.y1 + 0.16 + sub_h + 0.07) / h, textwrap.fill(headline, chars), fontsize=11.5,
                 fontweight="semibold", color=INK, ha="left", va="bottom", linespacing=1.2)
    if source:
        fig.text(x0, (box.y0 - 0.14) / h, source, fontsize=6.4, color=MUTED, ha="left", va="top")


def save(fig: Figure, base: str | Path, data=None, close: bool = True) -> list[Path]:
    """Write base.pdf and base.svg (vector, fonts embedded), base.png at 300 dpi, and base.csv when `data`
    (a pandas DataFrame of the plotted numbers) is given. Returns the paths written."""
    base = Path(base)
    base.parent.mkdir(parents=True, exist_ok=True)
    out = []
    for ext in ("pdf", "svg"):
        fig.savefig(base.with_suffix(f".{ext}"))
        out.append(base.with_suffix(f".{ext}"))
    fig.savefig(base.with_suffix(".png"), dpi=300)
    out.append(base.with_suffix(".png"))
    if data is not None:
        data.to_csv(base.with_suffix(".csv"), index=False)
        out.append(base.with_suffix(".csv"))
    if close:
        plt.close(fig)
    return out


# ------------------------------------------------------------------ helpers


def tint(colour: str, amount: float) -> str:
    """Mix a colour with white: amount 0 keeps it, 1 gives white."""
    r, g, b = mcolors.to_rgb(colour)
    return mcolors.to_hex((r + (1 - r) * amount, g + (1 - g) * amount, b + (1 - b) * amount))


def spread(ys: list[float], gap: float, lo: float | None = None, hi: float | None = None) -> list[float]:
    """Move label positions apart so neighbours are at least `gap` apart, keeping their order."""
    if not ys:
        return []
    order = np.argsort(ys)
    pos = np.array(ys, dtype=float)[order]
    for _ in range(200):
        moved = False
        for i in range(1, len(pos)):
            d = pos[i] - pos[i - 1]
            if d < gap:
                shift = (gap - d) / 2
                pos[i - 1] -= shift
                pos[i] += shift
                moved = True
        if lo is not None and pos[0] < lo:
            pos += lo - pos[0]
        if hi is not None and pos[-1] > hi:
            pos -= pos[-1] - hi
        if not moved:
            break
    out = np.empty(len(ys))
    out[order] = pos
    return list(out)


def _repel(ax, xs, ys, labels, colours, fontsize=6.0, iters=300) -> None:
    fig = ax.figure
    texts = [
        ax.annotate(t, (x, y), xytext=(4, 0), textcoords="offset points", fontsize=fontsize, color=c,
                    va="center", ha="left", zorder=5)
        for x, y, t, c in zip(xs, ys, labels, colours, strict=True)
    ]
    fig.canvas.draw()
    r = _renderer(fig)
    k = 72 / fig.dpi
    off = np.array([[4.0, 0.0] for _ in texts])
    pts = ax.transData.transform(np.column_stack([xs, ys]))
    axb = ax.get_window_extent(r)
    for _ in range(iters):
        boxes = [t.get_window_extent(r).expanded(1.05, 1.15) for t in texts]
        moved = False
        for i in range(len(texts)):
            bi = boxes[i]
            for j in range(len(texts)):
                if i == j:
                    continue
                bj = boxes[j]
                if bi.overlaps(bj):
                    dy = (bi.y0 + bi.y1) / 2 - (bj.y0 + bj.y1) / 2
                    off[i, 1] += (1.5 if dy >= 0 else -1.5) * k * 2
                    moved = True
            for p in pts:
                if bi.x0 - 1 < p[0] < bi.x1 + 1 and bi.y0 - 1 < p[1] < bi.y1 + 1:
                    off[i, 1] += k * 2 * (1 if (bi.y0 + bi.y1) / 2 >= p[1] else -1)
                    moved = True
            if bi.x1 > axb.x1:
                off[i, 0] -= (bi.width + 8) * k
                texts[i].set_ha("left")
            if bi.y1 > axb.y1:
                off[i, 1] -= k * 3
            if bi.y0 < axb.y0:
                off[i, 1] += k * 3
        for t, o in zip(texts, off, strict=True):
            t.set_position(tuple(o))
        if not moved:
            break
    for t, o, x, y, c in zip(texts, off, xs, ys, colours, strict=True):
        if abs(o[1]) > 6 or o[0] < 0:
            ha = t.get_ha()
            label = t.get_text()
            t.remove()
            ax.annotate(label, (x, y), xytext=tuple(o), textcoords="offset points", fontsize=fontsize, color=c,
                        va="center", ha=ha, zorder=5,
                        arrowprops=dict(arrowstyle="-", color=c, lw=0.4, alpha=0.6, shrinkA=1, shrinkB=2.5))


def repel(ax, xs, ys, labels, colours, fontsize=6.0, iters=300) -> None:
    """Label points directly: labels are nudged apart, get a thin leader line when moved, and a white halo so they
    stay legible over marks."""
    n = len(ax.texts)
    _repel(ax, xs, ys, labels, colours, fontsize=fontsize, iters=iters)
    for t in ax.texts[n:]:
        t.set_path_effects([pe.withStroke(linewidth=2.2, foreground="white")])


def spot_legend(ax, labels_colours: dict[str, str], others: str | None = None, **kw) -> None:
    """Legend for highlighted series (dot on a line), optionally with a grey entry for everything else."""
    hs = [plt.Line2D([], [], marker="o", color=c, ms=4, lw=1.6) for c in labels_colours.values()]
    labels = list(labels_colours)
    if others:
        hs.append(plt.Line2D([], [], color=CONTEXT, lw=1.0))
        labels.append(others)
    ax.legend(hs, labels, handlelength=1.8, **kw)


def flagged_marker(ax, x, y, colour: str, s: float = 26, z: int = 4) -> None:
    """Hollow, hatched marker for a value to treat with caution (in the report: scores inflated by memorisation)."""
    ax.scatter(x, y, s=s, facecolor="white", edgecolor=colour, hatch="//////", lw=1.0, zorder=z)
