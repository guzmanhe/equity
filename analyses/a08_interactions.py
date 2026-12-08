"""How performance, performance equity, cost and cost equity interact; which languages suffer.

Definitions (all per direction; English to X is the primary one)
  mean performance     mean pass@1 (%) over the 202 evaluated languages (pass = sentence chrF++ above the threshold)
  performance equity   pass-rate gap to French (lower = more equitable); the Gini of per-language pass@1 is in the tables
  mean cost            mean over languages of the billed cost of 1,000 sentences (USD), final attempts, incl. reasoning
  cost equity          Gini of the per-language cost (lower = more equitable), as in token-cost-equity; max/min in the tables
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from equitylib import compute as C
from equitylib import clear_style as cs
from equitylib import io, plots as P
from analyses import _common as K


def _cost_per_1k(df: pd.DataFrame, direction: str, like: pd.DataFrame) -> pd.DataFrame:
    c = io.wide(df, "cost_lang", "usd_per_sentence", direction).reindex(index=like.index, columns=like.columns) * 1000
    return c


def _tokens(df: pd.DataFrame, direction: str, metric: str, like: pd.DataFrame) -> pd.DataFrame:
    return io.wide(df, "cost_lang", metric, direction).reindex(index=like.index, columns=like.columns)


def model_table(df: pd.DataFrame, direction: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Per-model performance, cost and equity measures, plus the per-language pass@1 (%) and cost matrices."""
    perf = K.flores(df, K.PASS_METRIC, direction) * 100
    cost = _cost_per_1k(df, direction, perf)
    ok = cost.notna().all()                                   # models with a cost for every language
    perf, cost = perf.loc[:, ok], cost.loc[:, ok]
    comp = _tokens(df, direction, "completion_tokens_per_sentence", perf)
    reas = _tokens(df, direction, "reasoning_tokens_per_sentence", perf)
    t = pd.DataFrame({
        "mean_pass_pct": perf.mean(), "perf_gap": C.mean_gap(perf, scale=100, anchor=K.ANCHOR), "perf_gini": perf.apply(C.gini),
        "mean_cost_per_1k": cost.mean(), "cost_gini": cost.apply(C.gini), "cost_max_min": cost.apply(C.max_min_ratio),
        "cost_premium_over_cheapest": (cost / cost.min()).mean() - 1,
        "prompt_tokens_per_sentence": _tokens(df, direction, "prompt_tokens_per_sentence", perf).mean(),
        "completion_tokens_per_sentence": comp.mean(), "reasoning_tokens_per_sentence": reas.mean()})
    t["reasoning_to_completion_tokens"] = t.reasoning_tokens_per_sentence / t.completion_tokens_per_sentence   # can exceed 1
    t.index.name = "model"
    return t, perf, cost


def _corr(t: pd.DataFrame, pairs: list[tuple[str, str, str]]) -> pd.DataFrame:
    rows = [dict(question=q, x=x, y=y, n=len(t), spearman=C.spearman(t[x], t[y]), pearson=t[x].corr(t[y])) for q, x, y in pairs]
    return pd.DataFrame(rows)


def _joshi_colors(joshi: pd.Series) -> list[str]:
    return [cs.JOSHI_RAMP.get(str(int(j)), cs.JOSHI_RAMP['unknown']) if pd.notna(j) else cs.JOSHI_RAMP['unknown'] for j in joshi]


def language_scatter(ax, perf: pd.Series, cost: pd.Series, info: pd.DataFrame, label_n: int = 5, size: float = 14, relative: bool = False):
    """One point per language: billed cost of 1,000 sentences (x) against pass@1 (y), coloured by Joshi class. With
    ``relative``, cost is shown as a multiple of the model's cheapest language (as the tokenizer max/min ratio is)."""
    j = info.reindex(perf.index)
    if relative:
        cost = cost / cost.min()
    ax.scatter(cost, perf, s=size, c=_joshi_colors(j.joshi_class), edgecolor="white", linewidth=0.3, zorder=3)
    ax.set_xscale("log")
    pick = list(cost.sort_values(ascending=False).head(label_n).index)
    if not relative:                               # many languages share a pass rate of 0, so "lowest" labels are arbitrary there
        pick += list(perf.sort_values().head(label_n).index)
    pick = list(dict.fromkeys(pick))
    names = j["name"].astype(str)
    dup = names.duplicated(keep=False)
    lab = {l: (names[l].replace(" script", "") if dup[l] else names[l].split(" (")[0]) for l in pick}
    ax.margins(0.08)
    if label_n:
        ax.figure.canvas.draw()
        cs.repel(ax, cost[pick].to_numpy(), perf[pick].to_numpy(), [lab[l] for l in pick], [cs.INK2] * len(pick), fontsize=5.6)
    if relative:
        ticks = [v for v in (1, 1.5, 2, 3, 4, 6, 8) if cost.min() * 0.95 <= v <= cost.max() * 1.05]
        ax.xaxis.set_major_locator(plt.FixedLocator(ticks))
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}x"))
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
    else:
        P.cost_axis(ax)
    return C.spearman(cost, perf)


def joshi_handles():
    return [plt.Line2D([], [], marker="o", ls="", color=cs.JOSHI_RAMP[str(c)], ms=4.5,
                       label=f"class {c}" + (" (least resourced)" if c == 0 else " (most)" if c == 5 else "")) for c in range(6)] \
        + [plt.Line2D([], [], marker="o", ls="", color=cs.JOSHI_RAMP["unknown"], ms=4.5, label="unknown")]


def choose_representative(tabs: dict, flagged: dict) -> str:
    """A strong model whose cost is mostly the sentence itself, in both directions: it does not reproduce the references
    and reasoning tokens are under 10% of its completion tokens, so per-language cost reflects tokenization more than
    reasoning length. Among those, the one with the highest mean pass@1 out of English."""
    ok = None
    for d, (t, _, _) in tabs.items():
        good = set(t[(t.reasoning_to_completion_tokens < 0.10)].index) - flagged[d]
        ok = good if ok is None else ok & good
    t = tabs["en-x"][0]
    return t.loc[sorted(ok)].mean_pass_pct.idxmax()


def run(df: pd.DataFrame, out: Path, model: str | None = None) -> dict:
    info = io.languages(df)
    figs, res = [], {}
    tabs = {d: model_table(df, d) for d in K.DIRECTIONS}
    representative = model or choose_representative(tabs, {d: K.flagged(df, d) for d in K.DIRECTIONS})
    res["representative_model"] = representative
    frames, keep_frames = {}, {}
    for d in K.DIRECTIONS:
        sfx, fl, lab = K.suffix(d), K.flagged(df, d), K.DIRECTION_LABEL[d]
        t, perf, cost = tabs[d]
        t["reproduces_references"] = t.index.isin(fl)
        K.save_table(t.sort_values("mean_pass_pct", ascending=False), out, f"interactions_by_model{sfx}")
        keep = t[~t.index.isin(fl)]                                      # correlations leave out models that recall

        pairs = [("Are performance-equitable models worse performing?", "mean_pass_pct", "perf_gap"),
                 ("Are cost-equitable models more costly?", "mean_cost_per_1k", "cost_gini"),
                 ("Are performant models more costly?", "mean_cost_per_1k", "mean_pass_pct"),
                 ("Do both kinds of equity go hand in hand?", "cost_gini", "perf_gap")]
        corr = _corr(keep, pairs)
        K.save_table(corr, out, f"interactions_correlations{sfx}", index=False)
        res[d] = {r.question: round(r.spearman, 2) for r in corr.itertuples()}

        frames[d] = t.reset_index()
        keep_frames[d] = keep.reset_index()

        # which languages suffer: per-language cost vs performance
        lang_rho = pd.Series({m: C.spearman(cost[m], perf[m]) for m in perf.columns}, name="spearman_cost_vs_pass")
        K.save_table(lang_rho.to_frame().assign(reproduces_references=lambda x: x.index.isin(fl)), out,
                     f"languages_cost_vs_performance_correlations{sfx}")
        res[d]["median_language_level_rho_cost_vs_pass"] = round(float(lang_rho[~lang_rho.index.isin(fl)].median()), 2)

        rep = representative
        fig, ax = P.new_axes((cs.SINGLE * 1.6, 3.6))
        rho = language_scatter(ax, perf[rep], cost[rep], info, label_n=7, relative=True)
        res[d]["rho_cost_vs_pass_representative"] = round(rho, 2)
        pooled = pd.concat([perf[rep], cost[rep], cost[rep] / cost[rep].min()], axis=1, keys=["pass_pct", "cost", "cost_vs_cheapest_language"]).join(info.joshi_class)
        K.save_table(pooled.assign(name=info.name.reindex(pooled.index)), out, f"languages_cost_vs_performance_{P.short(rep)}{sfx}")
        ax.set_xlabel(f"billed cost relative to the model's cheapest language (log scale), {lab}")
        ax.set_ylabel(f"pass rate in the language (%), {lab}")
        P.key_legend(ax, joshi_handles(), ncol=4, y=-0.2)
        figs.append(P.finish(fig, K.fig_path(out, f"languages_cost_vs_performance{sfx}"),
                             f"For a representative model, costlier languages pass less: rank correlation {rho:.2f} across {len(perf)} languages, {lab}",
                             f"Billed cost per sentence, as a multiple of the cheapest language, against pass rate (sentence chrF++ ≥ {K.PASS_THRESHOLD}) per language, coloured by Joshi resource class; one model whose reasoning tokens are "
                             f"{t.loc[rep, 'reasoning_to_completion_tokens']:.0%} of its completion tokens", pooled.reset_index()).name)

        # the same for every model (small multiples)
        cols = 4
        rows_n = int(np.ceil(len(perf.columns) / cols))
        fig, axes = plt.subplots(rows_n, cols, figsize=(cs.DOUBLE, 1.45 * rows_n + 0.4), squeeze=False, sharex=True, sharey=True)
        for ax, m in zip(axes.ravel(), t.sort_values("mean_pass_pct", ascending=False).index):
            r = language_scatter(ax, perf[m], cost[m], info, label_n=0, size=5)
            ax.set_title(f"{P.short(m, fl)}  (rho {r:.2f})", fontsize=6.2, color=P.color_of(m) if P.is_spot(m) else cs.INK)
            ax.tick_params(labelsize=5.2)
            ax.set_xticks([], minor=True)
        for ax in axes.ravel()[len(perf.columns):]:
            ax.axis("off")
        fig.supxlabel(f"cost of 1,000 sentences in the language (USD), {lab}", fontsize=6.4, color=cs.INK2)
        fig.supylabel("pass rate in the language (%)", fontsize=6.4, color=cs.INK2)
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        fig.legend(handles=joshi_handles(), loc="lower center", ncol=7, fontsize=5.6, handletextpad=0.3, columnspacing=1.2)
        med = float(lang_rho[~lang_rho.index.isin(fl)].median())
        grid_data = pd.concat({m: pd.DataFrame({"pass_pct": perf[m], "cost_per_1k": cost[m]}) for m in perf.columns}, names=["model", "language"]).reset_index()
        figs.append(P.finish(fig, K.fig_path(out, f"languages_cost_vs_performance_grid{sfx}"),
                             f"The median model's per-language rank correlation between cost and pass rate is {med:.2f}, {lab}",
                             "Each panel is one model: cost of 1,000 sentences against pass rate for each of 202 languages, coloured by Joshi class; rho = Spearman", grid_data).name)
    # the four interaction scatters, both directions in one figure
    fl_x = K.flagged(df, "x-en")
    pe = "pass-rate gap to French (lower = more equitable)"
    ce = "cost equity, Gini of per-language cost (lower = more equitable)"
    cost_lab = "mean cost per 1,000 sentences (USD)"
    perf_lab = "mean pass rate over 202 languages (%)"
    for (x, y, name, what, xl, yl, logx) in (
            ("mean_pass_pct", "perf_gap", "interaction_perf_vs_perf_equity", "Mean performance and the language gap", perf_lab, pe, False),
            ("mean_cost_per_1k", "cost_gini", "interaction_cost_vs_cost_equity", "Mean cost and cost equity", cost_lab, ce, True),
            ("mean_cost_per_1k", "mean_pass_pct", "interaction_perf_vs_cost", "Mean cost and mean performance", cost_lab, perf_lab, True),
            ("cost_gini", "perf_gap", "interaction_perf_equity_vs_cost_equity", "Cost equity and the language gap", ce, pe, False)):
        fig, ax = P.new_axes((cs.DOUBLE, 4.0))
        data = P.scatter_directions(ax, frames, x, y, flagged=fl_x, logx=logx, cost_x=logx, fit=True)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        rho = {d: C.spearman(keep_frames[d][x], keep_frames[d][y]) for d in K.DIRECTIONS}
        figs.append(P.finish(fig, K.fig_path(out, name),
                             f"{what} have rank correlation {rho['en-x']:+.2f} out of English and {rho['x-en']:+.2f} into English",
                             "Per model, both directions (circle = English to X, triangle = X to English), FLORES-200; Spearman correlation leaves out models that "
                             f"reproduce the English reference (n = {len(keep_frames['en-x'])} and {len(keep_frames['x-en'])}); lines = linear fits", data).name)
    return {"figures": figs, **res}


if __name__ == "__main__":
    K.main(run)
