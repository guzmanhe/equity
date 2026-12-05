"""How performance, performance equity, cost, cost equity and model size interact; which languages suffer.

Definitions (all per direction; English to X is the primary one)
  mean performance     mean chrF++ over the 202 evaluated languages
  performance equity   1-AUC on chrF++ (lower = more equitable); the Gini of per-language chrF++ is in the tables
  mean cost            mean over languages of the realised cost of 1,000 sentences (USD), final attempts, incl. reasoning
  cost equity          Gini of the per-language cost (lower = more equitable), as in token-cost-equity; max/min in the tables
  model size           total parameters (billions) from data/model_sizes.csv, only where known
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from equitylib import compute as C
from equitylib import io, palette as PAL, plots as P
from analyses import _common as K

MIN_SIZES = 4          # size figures need at least this many models with a known size


def _cost_per_1k(df: pd.DataFrame, direction: str, like: pd.DataFrame) -> pd.DataFrame:
    c = io.wide(df, "cost_lang", "usd_per_sentence", direction).reindex(index=like.index, columns=like.columns) * 1000
    return c


def _tokens(df: pd.DataFrame, direction: str, metric: str, like: pd.DataFrame) -> pd.DataFrame:
    return io.wide(df, "cost_lang", metric, direction).reindex(index=like.index, columns=like.columns)


def model_table(df: pd.DataFrame, direction: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Per-model performance, cost and equity measures, plus the per-language chrF++ and cost matrices."""
    perf = K.flores(df, "chrfpp", direction)
    cost = _cost_per_1k(df, direction, perf)
    ok = cost.notna().all()                                   # models with a cost for every language
    perf, cost = perf.loc[:, ok], cost.loc[:, ok]
    comp = _tokens(df, direction, "completion_tokens_per_sentence", perf)
    reas = _tokens(df, direction, "reasoning_tokens_per_sentence", perf)
    t = pd.DataFrame({
        "mean_chrfpp": perf.mean(), "perf_gap_1_minus_auc": C.gap_auc(perf, scale=100), "perf_gini": perf.apply(C.gini),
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


def _scatter(t, x, y, name, title, xlabel, ylabel, fl, out, logx=False, fit=True, frontier=None, note=None, cost_x=False):
    d = t.reset_index()
    fig, ax = P.new_axes()
    P.scatter_models(ax, d, x, y, logx=logx, fit=fit, flagged=fl, frontier=frontier, xlabel=xlabel, ylabel=ylabel, cost_x=cost_x)
    rho = C.spearman(t[x], t[y])
    ax.set_title(title)
    ax.text(0.99, 0.02, f"Spearman rho = {rho:.2f} (n = {len(t)})" + (f"; {note}" if note else ""), transform=ax.transAxes,
            ha="right", fontsize=8.5, color=P.MUTE)
    P.lab_legend(ax, d.model)
    if fl:
        P.dagger_note(fig)
    return P.save(fig, K.fig_path(out, name)).name


def _joshi_colors(joshi: pd.Series) -> list[str]:
    return [PAL.JOSHI_COLORS.get(int(j), PAL.JOSHI_UNKNOWN) if pd.notna(j) else PAL.JOSHI_UNKNOWN for j in joshi]


def language_scatter(ax, perf: pd.Series, cost: pd.Series, info: pd.DataFrame, label_n: int = 5, size: float = 26):
    """One point per language: realised cost of 1,000 sentences (x) against chrF++ (y), coloured by Joshi class."""
    j = info.reindex(perf.index)
    ax.scatter(cost, perf, s=size, c=_joshi_colors(j.joshi_class), edgecolor="#333333", linewidth=0.3, zorder=3)
    ax.set_xscale("log")
    pick = list(cost.sort_values(ascending=False).head(label_n).index) + list(perf.sort_values().head(label_n).index)
    pick = list(dict.fromkeys(pick))
    names = j["name"].astype(str)
    dup = names.duplicated(keep=False)
    lab = {l: (names[l].replace(" script", "") if dup[l] else names[l].split(" (")[0]) for l in pick}
    ax.margins(0.08)
    if label_n:
        P.label_points(ax, cost[pick].to_numpy(), perf[pick].to_numpy(), [lab[l] for l in pick], size=7.5)
    P.cost_axis(ax)
    return C.spearman(cost, perf)


def choose_representative(tabs: dict, flagged: dict) -> str:
    """A strong model whose cost is mostly the sentence itself, in both directions: it does not reproduce the references
    and reasoning tokens are under 10% of its completion tokens, so per-language cost reflects tokenization more than
    reasoning length. Among those, the one with the highest mean chrF++ out of English."""
    ok = None
    for d, (t, _, _) in tabs.items():
        good = set(t[(t.reasoning_to_completion_tokens < 0.10)].index) - flagged[d]
        ok = good if ok is None else ok & good
    t = tabs["en-x"][0]
    return t.loc[sorted(ok)].mean_chrfpp.idxmax()


def run(df: pd.DataFrame, out: Path, model: str | None = None) -> dict:
    info = io.languages(df)
    figs, res = [], {}
    sizes = io.model_sizes(df)
    tabs = {d: model_table(df, d) for d in K.DIRECTIONS}
    representative = model or choose_representative(tabs, {d: K.flagged(df, d) for d in K.DIRECTIONS})
    res["representative_model"] = representative
    for d in K.DIRECTIONS:
        sfx, fl, lab = K.suffix(d), K.flagged(df, d), K.DIRECTION_LABEL[d]
        t, perf, cost = tabs[d]
        t["reproduces_references"] = t.index.isin(fl)
        t["params_total_b"] = sizes.reindex(t.index)
        K.save_table(t.sort_values("mean_chrfpp", ascending=False), out, f"interactions_by_model{sfx}")
        keep = t[~t.index.isin(fl)]                                      # correlations leave out models that recall

        pairs = [("Are performance-equitable models worse performing?", "mean_chrfpp", "perf_gap_1_minus_auc"),
                 ("Are cost-equitable models more costly?", "mean_cost_per_1k", "cost_gini"),
                 ("Are performant models more costly?", "mean_cost_per_1k", "mean_chrfpp"),
                 ("Do both kinds of equity go hand in hand?", "cost_gini", "perf_gap_1_minus_auc")]
        corr = _corr(keep, pairs)
        K.save_table(corr, out, f"interactions_correlations{sfx}", index=False)
        res[d] = {r.question: round(r.spearman, 2) for r in corr.itertuples()}

        pe = "1-AUC on chrF++ (lower = more equitable)"
        ce = "Cost equity: Gini of per-language cost (lower = more equitable)"
        cost_lab = f"Mean cost per 1,000 sentences (USD, log scale), {lab}"
        figs.append(_scatter(t, "mean_chrfpp", "perf_gap_1_minus_auc", f"interaction_perf_vs_perf_equity{sfx}",
                             f"Mean performance vs performance equity, {lab}", f"Mean chrF++ across languages, {lab}", pe, fl, out,
                             note="rho excludes models marked †" if fl else None))
        figs.append(_scatter(t, "mean_cost_per_1k", "cost_gini", f"interaction_cost_vs_cost_equity{sfx}",
                             f"Mean cost vs cost equity, {lab}", cost_lab, ce, fl, out, logx=True, cost_x=True))
        figs.append(_scatter(t, "mean_cost_per_1k", "mean_chrfpp", f"interaction_perf_vs_cost{sfx}",
                             f"Mean performance vs mean cost, {lab}", cost_lab, f"Mean chrF++ across languages, {lab}", fl, out, logx=True, cost_x=True))
        figs.append(_scatter(t, "cost_gini", "perf_gap_1_minus_auc", f"interaction_perf_equity_vs_cost_equity{sfx}",
                             f"Performance equity vs cost equity, {lab}", ce, pe, fl, out))

        # model size (only where known)
        known = t.dropna(subset=["params_total_b"])
        if len(known) >= MIN_SIZES:
            figs.append(_scatter(known, "params_total_b", "perf_gap_1_minus_auc", f"interaction_perf_equity_vs_size{sfx}",
                                 f"Performance equity vs model size, {lab}", "Total parameters (billions, log scale)", pe, fl, out, logx=True, fit=False))
            figs.append(_scatter(known, "params_total_b", "cost_gini", f"interaction_cost_equity_vs_size{sfx}",
                                 f"Cost equity vs model size, {lab}", "Total parameters (billions, log scale)", ce, fl, out, logx=True, fit=False))
        else:
            res.setdefault("size_figures", f"skipped: {len(known)} model(s) have a size in data/model_sizes.csv (need {MIN_SIZES})")

        # which languages suffer: per-language cost vs performance
        lang_rho = pd.Series({m: C.spearman(cost[m], perf[m]) for m in perf.columns}, name="spearman_cost_vs_chrfpp")
        K.save_table(lang_rho.to_frame().assign(reproduces_references=lambda x: x.index.isin(fl)), out,
                     f"languages_cost_vs_performance_correlations{sfx}")
        res[d]["median_language_level_rho_cost_vs_chrfpp"] = round(float(lang_rho[~lang_rho.index.isin(fl)].median()), 2)

        rep = representative
        fig, ax = P.new_axes((9.5, 7.0))
        rho = language_scatter(ax, perf[rep], cost[rep], info)
        res[d]["rho_cost_vs_chrfpp_representative"] = round(rho, 2)
        pooled = pd.concat([perf[rep], cost[rep]], axis=1, keys=["chrfpp", "cost"]).join(info.joshi_class)
        K.save_table(pooled.assign(name=info.name.reindex(pooled.index)), out, f"languages_cost_vs_performance_{P.short(rep)}{sfx}")
        ax.set_xlabel(f"Cost of 1,000 sentences in the language (USD, log scale), {lab}")
        ax.set_ylabel(f"chrF++ in the language, {lab}")
        ax.set_title(f"Cost vs performance per language: {P.short(rep, fl)}")
        ax.text(0.99, 0.98, f"Spearman rho = {rho:.2f} across {len(perf)} languages\n"
                            f"reasoning tokens = {t.loc[rep, 'reasoning_to_completion_tokens']:.0%} of completion tokens", transform=ax.transAxes,
                ha="right", va="top", fontsize=8.5, color=P.MUTE)
        handles = [plt.Line2D([], [], marker="o", ls="", color=PAL.JOSHI_COLORS[c], label=f"class {c}" + (" (least resourced)" if c == 0 else " (most)" if c == 5 else ""))
                   for c in range(6)] + [plt.Line2D([], [], marker="o", ls="", color=PAL.JOSHI_UNKNOWN, label="unknown")]
        ax.legend(handles=handles, title="Joshi class", loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
        if rep in fl:
            P.dagger_note(fig)
        figs.append(P.save(fig, K.fig_path(out, f"languages_cost_vs_performance{sfx}")).name)

        # the same for every model (small multiples)
        cols = 4
        rows_n = int(np.ceil(len(perf.columns) / cols))
        fig, axes = plt.subplots(rows_n, cols, figsize=(14, 3.1 * rows_n), squeeze=False)
        for ax, m in zip(axes.ravel(), t.sort_values("mean_chrfpp", ascending=False).index):
            ax.grid(axis="y", color=PAL.GRID_Y, lw=0.8, alpha=0.8)
            r = language_scatter(ax, perf[m], cost[m], info, label_n=0, size=10)
            ax.set_title(f"{P.short(m, fl)}  (rho {r:.2f})", fontsize=9)
            ax.tick_params(labelsize=7)
            ax.set_xticks([], minor=True)
        for ax in axes.ravel()[len(perf.columns):]:
            ax.axis("off")
        fig.supxlabel(f"Cost of 1,000 sentences in the language (USD, log scale), {lab}", fontsize=9)
        fig.supylabel(f"chrF++ in the language", fontsize=9)
        fig.suptitle(f"Cost vs performance per language, every model: {lab}", x=0.01, ha="left", fontsize=12.5, fontweight="bold")
        if fl:
            P.dagger_note(fig)
        fig.tight_layout(rect=(0, 0.02, 1, 0.97))
        figs.append(P.save(fig, K.fig_path(out, f"languages_cost_vs_performance_grid{sfx}")).name)
    return {"figures": figs, **res}


if __name__ == "__main__":
    K.main(run)
