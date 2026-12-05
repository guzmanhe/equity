"""Tokenization equity (Gini and max/min of per-language token counts) against performance equity (1-AUC2).

Two language sets are used. The comparison with performance uses the 202 evaluated languages (English is not a
target). The cumulative token curves use ``include_english=True`` by default: all 203 languages of token-cost-equity,
English first, N from 2, so they line up with and reproduce its ``gini_flores200.csv`` and ``ratio_flores200.csv``."""
from pathlib import Path

import pandas as pd

from equitylib import compute as C
from equitylib import export as X
from equitylib import io, plots as P
from analyses import _common as K


def run(df: pd.DataFrame, out: Path, include_english: bool = True) -> dict:
    all_tokens = io.wide(df, "tokens", "token_count")                                # every language the token file has
    langs_tok = [l for l in io.languages(df).index if l in all_tokens.index and (include_english or l != "eng_Latn")]
    figs, res = [], {}
    for d in K.DIRECTIONS:
        pass_w, sfx, fl, lab = K.flores(df, "pass_rate_50", d), K.suffix(d), K.flagged(df, d), K.DIRECTION_LABEL[d]
        langs = list(pass_w.index)
        tokens = all_tokens.reindex(langs)                                           # rows languages, columns tokenizers
        tmap = io.tokenizer_map(df).reindex(pass_w.columns)

        tok = pd.DataFrame({"token_gini": tokens.apply(C.gini), "token_max_min": tokens.apply(C.max_min_ratio)})
        tok["token_gini_" + str(len(langs_tok))] = all_tokens.reindex(langs_tok).apply(C.gini)
        tok["token_max_min_" + str(len(langs_tok))] = all_tokens.reindex(langs_tok).apply(C.max_min_ratio)
        t = tmap.join(tok, on="tokenizer")
        t["one_minus_auc2"] = C.gap_auc(pass_w)
        t["avg_pass_pct"] = pass_w.mean() * 100
        t["reproduces_references"] = t.index.isin(fl)
        t = t.sort_values("token_gini")
        t.index.name = "model"
        K.save_table(t, out, f"tokenization_vs_performance{sfx}")

        rows = []
        for label, sub in (("all models", t), ("exact tokenizer matches", t[t.match == "exact"])):
            for x in ("token_gini", "token_max_min"):
                rows.append(dict(models=label, n=len(sub), token_metric=x,
                                 spearman_with_auc2=C.spearman(sub[x], sub.one_minus_auc2),
                                 pearson_with_auc2=sub[x].corr(sub.one_minus_auc2),
                                 spearman_with_avg_pass=C.spearman(sub[x], sub.avg_pass_pct)))
        corr = pd.DataFrame(rows)
        K.save_table(corr, out, f"tokenization_correlations{sfx}", index=False)

        dd = t.reset_index()
        for x, name, xl in (("token_gini", "tokenization_gini_vs_auc2", "Tokenization equity: Gini of per-language token counts"),
                            ("token_max_min", "tokenization_maxmin_vs_auc2", "Tokenization equity: max/min ratio of per-language token counts")):
            fig, ax = P.new_axes()
            P.scatter_models(ax, dd, x, "one_minus_auc2", hollow=(dd.match == "proxy"), fit=True, flagged=fl, xlabel=xl,
                             ylabel=f"Performance equity: 1-AUC2, {lab} (lower = more even)")
            ax.set_title(f"Tokenization equity vs performance equity, {lab}")
            P.lab_legend(ax, dd.model, loc="upper left")
            ax.text(0.99, 0.02, "hollow = proxy tokenizer (related model); dotted = linear fit", transform=ax.transAxes,
                    ha="right", fontsize=8.5, color=P.MUTE)
            if fl:
                P.dagger_note(fig)
            figs.append(P.save(fig, K.fig_path(out, name + sfx)).name)
        res[d] = {"spearman_gini_vs_auc2_all": round(corr.iloc[0].spearman_with_auc2, 3),
                  "spearman_gini_vs_auc2_exact": round(corr.iloc[2].spearman_with_auc2, 3)}

    # token-cost-equity style curve: Gini of token counts as languages are added (independent of direction)
    cg = C.cumulative_stat(all_tokens, langs_tok, C.gini)
    X.write_long(X.curve_long(cg, "gini"), out, "gini_flores200", digits=15)                 # same schema as token-cost-equity
    X.write_long(X.curve_long(C.cumulative_stat(all_tokens, langs_tok, C.max_min_ratio), "max_min_ratio"), out, "ratio_flores200", digits=15)
    fig, ax = P.new_axes((11, 6.2))
    P.cumulative_lines(ax, cg, ylabel=f"Gini of token counts over the first N languages ({len(langs_tok)} languages{', English first' if include_english else ''})",
                       xlabel="Number of languages in the set (most resourced first)")
    ax.set_title("Tokenization Gini as languages are added")
    figs.append(P.save(fig, K.fig_path(out, "tokenization_gini_cumulative")).name)
    return {"figures": figs, **res}


if __name__ == "__main__":
    K.main(run)
