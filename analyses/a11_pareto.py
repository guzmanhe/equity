"""Cost against performance and against performance equity, per model, with Pareto frontiers (FLORES-200, English to X).

Panel a: mean billed cost per 1,000 sentences (USD) against the average pass rate over all evaluated languages; a model is
on the frontier when no other model is both cheaper and passes more. Panel b: for the models on that frontier, mean cost
against mean pass rate over the N most resourced languages, N = 10 to all, one independent line per model. The cost and pass-rate-gap frontier is kept in the table (on_gap_frontier) but no longer plotted. Cost is as in ``a08_interactions`` (billed
cost of the final attempt of each sentence, reasoning included, averaged over languages). The table also gives each
model's cost as a multiple of the cheapest model's, and the spread of its per-language cost relative to its cheapest
language (max/min), the cost counterpart of the tokenizer max/min ratio.

Also: the language-level link pooled over models. Each language's cost relative to the model's cheapest language, and
its pass rate, are taken per model and then the median over models; the table compares the quarters of languages by
relative cost."""
from pathlib import Path

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from equitylib import clear_style as cs
from equitylib import compute as C
from equitylib import io, plots as P
from analyses import _common as K
from analyses.a08_interactions import model_table


def _frontier_panel(ax, t: pd.DataFrame, y: str, y_better: str, ylabel: str, tag: str, x: str = "mean_cost_per_1k",
                    xlabel: str = "mean cost per 1,000 sentences (USD, log scale)", cost_x: bool = True):
    on = K.frontier(t, x, y, x_better="low", y_better=y_better)
    ax.set_xscale("log")
    ft = t[on].sort_values(x)
    # step line through the frontier: each frontier model is the best available up to the next, cheaper-to-dearer
    xs, ys = [], []
    for i, (m, r) in enumerate(ft.iterrows()):
        if i:
            xs.append(r[x]); ys.append(ys[-1])
        xs.append(r[x]); ys.append(r[y])
    ax.plot(xs, ys, color=cs.INK2, lw=0.9, zorder=2, drawstyle="default")
    for m, r in t.iterrows():
        c = P.color_of(m)
        ax.scatter(r[x], r[y], s=26 if P.is_spot(m) else 18, color=c, lw=0, zorder=3)
        if on[t.index.get_loc(m)]:
            ax.scatter(r[x], r[y], s=62, facecolor="none", edgecolor=cs.INK, lw=0.8, zorder=4)
    ax.margins(0.12)
    # frontier labels avoid the step line, which leaves each point to the right and meets it vertically: left of the point,
    # or above and to the right in the left half of the panel (so they stay clear of the y axis)
    lx = np.log10(t[x])
    for m in ft.index:
        left_half = (np.log10(t.loc[m, x]) - lx.min()) / (lx.max() - lx.min()) < 0.5
        off, ha, va = ((5, 5), "left", "bottom") if left_half else ((-7, 0), "right", "center")   # clear of the y axis and the line
        ax.annotate(P.short(m), (t.loc[m, x], t.loc[m, y]), xytext=off, textcoords="offset points",
                    ha=ha, va=va, fontsize=5.6, color=P.color_of(m) if P.is_spot(m) else cs.INK2,
                    path_effects=[pe.withStroke(linewidth=2.2, foreground="white")], zorder=6)
    lab = [m for m in t.index if P.is_spot(m) and m not in ft.index]
    ax.figure.canvas.draw()
    cs.repel(ax, t.loc[lab, x].to_numpy(), t.loc[lab, y].to_numpy(), [P.short(m) for m in lab],
             [P.color_of(m) for m in lab], fontsize=5.6)
    if cost_x:
        P.cost_axis(ax)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.text(-0.02, 1.04, tag, transform=ax.transAxes, fontsize=8, fontweight="bold", color=cs.INK, ha="right")
    return on


FIRST_N = 10                       # cumulative curves from the top 10 to all languages
MARK_NS = (10, 30, 50, 100)        # plus all languages
TURN_N = 30                        # after the top 30, every model's running pass rate falls and its running cost rises


def _model_curves(ax, perf: pd.DataFrame, cost: pd.DataFrame, models: list[str], tag: str) -> pd.DataFrame:
    """For each model, mean cost against mean pass rate over the N most resourced languages, N = 10 to all: one independent
    line per model (no frontier), with markers at selected N."""
    curve_ns, mark_ns = range(FIRST_N, len(perf) + 1), (*MARK_NS, len(perf))
    spare = iter(c for c in (cs.CATEGORICAL[1], cs.CATEGORICAL[3], cs.CATEGORICAL[4]) if c not in {P.color_of(m) for m in models})
    rows = []
    for m in models:
        col = P.color_of(m) if P.is_spot(m) else next(spare)
        c = cost[m].expanding().mean().iloc[[n - 1 for n in curve_ns]]
        q = perf[m].expanding().mean().iloc[[n - 1 for n in curve_ns]]
        ax.plot(c, q, color=col, lw=1.2, zorder=2)
        for n in mark_ns:
            ax.scatter(c.iloc[n - FIRST_N], q.iloc[n - FIRST_N], s=16, color=col, lw=0, zorder=3)
        ax.scatter(c.iloc[TURN_N - FIRST_N], q.iloc[TURN_N - FIRST_N], s=60, facecolor="none", edgecolor=cs.INK, lw=0.8, zorder=4)
        rows += [dict(model=m, top_n=n, mean_cost_per_1k=c.iloc[i], mean_pass_pct=q.iloc[i]) for i, n in enumerate(curve_ns)]
        top = int(np.argmax(q.to_numpy()))
        ax.annotate(P.short(m), (c.iloc[top], q.iloc[top]), xytext=(0, 5), textcoords="offset points", ha="center", va="bottom",
                    fontsize=5.6, color=col, path_effects=[pe.withStroke(linewidth=2.2, foreground="white")], zorder=6)
    r = pd.DataFrame(rows)
    # mark N on the curve furthest to the right, so the N markers are readable once
    m0 = max(models, key=lambda m: cost[m].mean())
    g = r[r.model == m0].set_index("top_n")
    for n in mark_ns:
        ax.annotate(f"top {n}" if n < len(perf) else f"all {n}", (g.loc[n, "mean_cost_per_1k"], g.loc[n, "mean_pass_pct"]), xytext=(6, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=5.2, color=cs.INK if n == TURN_N else cs.INK2, fontweight="bold" if n == TURN_N else "normal", path_effects=[pe.withStroke(linewidth=2.2, foreground="white")])
    ax.set_xscale("log")
    ax.margins(x=0.15, y=0.12)
    P.cost_axis(ax)
    ax.set_xlabel("mean cost per 1,000 sentences (USD, log scale)")
    ax.set_ylabel("average pass rate over the top N languages (%)")
    ax.text(-0.02, 1.04, tag, transform=ax.transAxes, fontsize=8, fontweight="bold", color=cs.INK, ha="right")
    return r


def run(df: pd.DataFrame, out: Path) -> dict:
    t, perf, cost = model_table(df, "en-x")                     # perf: pass@1 in %, cost: USD per 1,000 sentences
    t = t[~t.index.isin(K.flagged(df, "en-x"))].copy()
    cheapest = t.mean_cost_per_1k.min()
    t["cost_vs_cheapest_model"] = t.mean_cost_per_1k / cheapest
    t["cost_max_min_over_languages"] = (cost.max() / cost.min()).reindex(t.index)

    fig, axes = plt.subplots(1, 2, figsize=(cs.DOUBLE, 3.4))
    t["on_pass_frontier"] = _frontier_panel(axes[0], t, "mean_pass_pct", "high", f"average pass rate over {len(perf)} languages (%)", "a")
    t["on_gap_frontier"] = K.frontier(t, "mean_cost_per_1k", "perf_gap", x_better="low", y_better="low")
    curves = _model_curves(axes[1], perf, cost, list(t.index[t.on_pass_frontier].sort_values()), "b")
    # same cost axis in both panels, so the curves in b can be read against the models in a
    lo = min(a.get_xlim()[0] for a in axes); hi = max(a.get_xlim()[1] for a in axes)
    for a in axes:
        a.set_xlim(lo, hi)
        P.cost_axis(a)
    fig.tight_layout(w_pad=2.5)
    K.save_table(curves.set_index(["model", "top_n"]), out, "pareto_cost_curves_top_n")
    fp, fg = list(t.index[t.on_pass_frontier]), list(t.index[t.on_gap_frontier])
    fig_name = P.finish(fig, K.fig_path(out, "pareto_cost"),
                        f"Only {len(fp)} models are on the cost and pass-rate frontier",
                        "FLORES-200 English to X: mean billed cost of 1,000 sentences (log scale) against the average pass rate; (a) all models "
                        f"over {len(perf)} languages, ring = Pareto frontier; (b) the frontier models, averaged over the top N languages, N = 10 to {len(perf)}; "
                        "ring = top 30, after which every curve moves down and to the right",
                        t.reset_index()[["model", "mean_cost_per_1k", "mean_pass_pct", "perf_gap", "on_pass_frontier", "on_gap_frontier"]]).name
    t = t.sort_values("mean_cost_per_1k")
    K.save_table(t[["mean_cost_per_1k", "cost_vs_cheapest_model", "mean_pass_pct", "perf_gap", "cost_gini", "cost_max_min_over_languages",
                    "on_pass_frontier", "on_gap_frontier"]], out, "pareto_cost")

    # cost equity against performance equity: billed-cost ratio (max/min over languages) against the average gap, both
    # lower is better; a model is on this frontier when no other model has both a smaller cost spread and a smaller gap
    e = t.assign(perf_gap_pts=t.perf_gap * 100)
    fig, ax = plt.subplots(figsize=(cs.SINGLE * 1.25, 3.0))
    t["on_equity_frontier"] = _frontier_panel(ax, e, "perf_gap_pts", "low", f"average gap over {len(perf)} languages (points)", "",
                                              x="cost_max_min_over_languages", cost_x=False,
                                              xlabel="billed-cost ratio, most to least expensive language (log scale)")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}×"))
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xticks([3, 4, 6, 8, 10, 13])
    fig.tight_layout()
    fe = list(t.index[t.on_equity_frontier])
    eq_name = P.finish(fig, K.fig_path(out, "pareto_equity"),
                       f"{len(fe)} models are on the cost-equity and performance-equity frontier",
                       "FLORES-200 English to X: billed-cost ratio (max/min over languages, log scale) against the average gap to French; "
                       "lower is more equitable on both axes; ring = Pareto frontier",
                       e.reset_index()[["model", "cost_max_min_over_languages", "perf_gap_pts", "on_equity_frontier"]]
                       if "on_equity_frontier" in e else t.reset_index()[["model", "cost_max_min_over_languages", "perf_gap", "on_equity_frontier"]]).name
    K.save_table(t[["cost_max_min_over_languages", "perf_gap", "mean_pass_pct", "on_equity_frontier"]].sort_values("cost_max_min_over_languages"),
                 out, "pareto_equity")

    # language level, pooled over models: cost relative to each model's cheapest language
    rel = (cost / cost.min()).loc[:, t.index]
    lang = pd.DataFrame({"median_cost_vs_cheapest_language": rel.median(axis=1), "median_pass_pct": perf.loc[:, t.index].median(axis=1)})
    lang["cost_quarter"] = pd.qcut(lang.median_cost_vs_cheapest_language, 4, labels=["cheapest", "second", "third", "costliest"])
    lang.index.name = "lang"
    K.save_table(lang.join(io.languages(df)[["name"]]), out, "languages_relative_cost_vs_pass")
    q = lang.groupby("cost_quarter", observed=True).agg(n=("median_pass_pct", "size"), median_cost_vs_cheapest=("median_cost_vs_cheapest_language", "median"),
                                                        median_pass_pct=("median_pass_pct", "median"), share_failing_for_median_model=("median_pass_pct", lambda s: (s == 0).mean()))
    K.save_table(q, out, "languages_relative_cost_quarters")
    return {"figures": [fig_name, eq_name], "pass_frontier": [P.short(m) for m in fp], "gap_frontier": [P.short(m) for m in fg],
            "equity_frontier": [P.short(m) for m in fe],
            "rho_language_relative_cost_vs_pass": round(C.spearman(lang.median_cost_vs_cheapest_language, lang.median_pass_pct), 2),
            "tables": ["pareto_cost", "pareto_equity", "pareto_cost_curves_top_n", "languages_relative_cost_vs_pass", "languages_relative_cost_quarters"]}


if __name__ == "__main__":
    K.main(run)
