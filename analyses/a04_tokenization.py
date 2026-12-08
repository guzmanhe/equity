"""Tokenization equity (Gini and max/min of per-language token counts) against performance equity (pass-rate gap).

Two language sets are used. The comparison with performance uses the 202 evaluated languages (English is not a
target). The cumulative token curves use ``include_english=True`` by default: all 203 languages of token-cost-equity,
English first, N from 2, so they line up with and reproduce its ``gini_flores200.csv`` and ``ratio_flores200.csv``."""
from pathlib import Path

import pandas as pd

from equitylib import compute as C
from equitylib import clear_style as cs
from equitylib import export as X
from equitylib import io, plots as P
from analyses import _common as K


def run(df: pd.DataFrame, out: Path, include_english: bool = True) -> dict:
    all_tokens = io.wide(df, "tokens", "token_count")                                # every language the token file has
    langs_tok = [l for l in io.languages(df).index if l in all_tokens.index and (include_english or l != "eng_Latn")]
    figs, res, frames = [], {}, {}
    for d in K.DIRECTIONS:
        pass_w, sfx, fl = K.flores(df, K.PASS_METRIC, d), K.suffix(d), K.flagged(df, d)
        langs = list(pass_w.index)
        tokens = all_tokens.reindex(langs)                                           # rows languages, columns tokenizers
        tmap = io.tokenizer_map(df).reindex(pass_w.columns)

        tok = pd.DataFrame({"token_gini": tokens.apply(C.gini), "token_max_min": tokens.apply(C.max_min_ratio)})
        tok["token_gini_" + str(len(langs_tok))] = all_tokens.reindex(langs_tok).apply(C.gini)
        tok["token_max_min_" + str(len(langs_tok))] = all_tokens.reindex(langs_tok).apply(C.max_min_ratio)
        t = tmap.join(tok, on="tokenizer")
        t["pass_rate_gap"] = C.mean_gap(pass_w, anchor=K.ANCHOR)
        t["avg_pass_pct"] = pass_w.mean() * 100
        t["reproduces_references"] = t.index.isin(fl)
        t = t.sort_values("token_gini")
        t.index.name = "model"
        K.save_table(t, out, f"tokenization_vs_performance{sfx}")
        frames[d] = t.reset_index()

        rows = []
        for label, sub in (("all models", t), ("exact tokenizer matches", t[t.match == "exact"])):
            # the *_203 columns are the values of the report's tokenizer table (token-cost-equity, English included)
            for x in ("token_gini", "token_max_min", f"token_gini_{len(langs_tok)}", f"token_max_min_{len(langs_tok)}"):
                rows.append(dict(models=label, n=len(sub), token_metric=x,
                                 spearman_with_pass_rate_gap=C.spearman(sub[x], sub.pass_rate_gap),
                                 pearson_with_pass_rate_gap=sub[x].corr(sub.pass_rate_gap),
                                 spearman_with_avg_pass=C.spearman(sub[x], sub.avg_pass_pct)))
        corr = pd.DataFrame(rows)
        K.save_table(corr, out, f"tokenization_correlations{sfx}", index=False)
        gini = corr[corr.token_metric == "token_gini"].set_index("models").spearman_with_pass_rate_gap
        res[d] = {"spearman_gini_vs_pass_rate_gap_all": round(gini["all models"], 3),
                  "spearman_gini_vs_pass_rate_gap_exact": round(gini["exact tokenizer matches"], 3)}

    proxies = set(frames["en-x"].loc[frames["en-x"].match == "proxy", "model"])
    for x, name, xl, what in (("token_gini", "tokenization_gini_vs_pass_rate_gap", "tokenization Gini of per-language token counts (lower = more even)", "Gini"),
                              ("token_max_min", "tokenization_maxmin_vs_pass_rate_gap", "tokenization max/min ratio of per-language token counts (lower = more even)", "max/min ratio")):
        fig, ax = P.new_axes((cs.DOUBLE, 4.0))
        data = P.scatter_directions(ax, frames, x, "pass_rate_gap", hollow=proxies, flagged=K.flagged(df, "x-en"), fit=True, connect="line",
                                    hollow_label="proxy tokenizer (related model)")
        ax.set_xlabel(xl)
        ax.set_ylabel("pass-rate gap (lower = more even)")
        r = {d: K.rho_excl(frames[d].set_index("model"), x, "pass_rate_gap", K.flagged(df, d)) for d in K.DIRECTIONS}
        figs.append(P.finish(fig, K.fig_path(out, name),
                             f"Tokenization {what} and the pass-rate gap are rank-correlated at {r['en-x']:+.2f} out of English and {r['x-en']:+.2f} into English",
                             f"Per model: tokenization equity of its tokenizer against its pass-rate gap (pass = sentence chrF++ ≥ {K.PASS_THRESHOLD}), FLORES-200, both directions; "
                             "hollow = proxy tokenizer; hatched = reproduces the English reference (left out of the correlation)", data).name)

    # token-cost-equity style curve: Gini of token counts as languages are added (independent of direction)
    cg = C.cumulative_stat(all_tokens, langs_tok, C.gini)
    X.write_long(X.curve_long(cg, "gini"), out, "gini_flores200", digits=15)                 # same schema as token-cost-equity
    X.write_long(X.curve_long(C.cumulative_stat(all_tokens, langs_tok, C.max_min_ratio), "max_min_ratio"), out, "ratio_flores200", digits=15)
    fig, ax = P.new_axes((cs.DOUBLE, 3.8))
    tm = io.tokenizer_map(df)
    spot = {tm.loc[m, "tokenizer"]: c for m, c in P.HIGHLIGHT.items() if m in tm.index and tm.loc[m, "tokenizer"] in cg.columns}
    P.cumulative_lines(ax, cg, ylabel="Gini of token counts over the first N languages", others_label="other tokenizers", spot=spot)
    figs.append(P.finish(fig, K.fig_path(out, "tokenization_gini_cumulative"),
                         f"Token-count inequality across tokenizers rises from a median Gini of {cg.loc[50].median():.2f} at 50 languages to {cg.iloc[-1].median():.2f} at {len(langs_tok)}",
                         f"Gini of per-language token counts over the first N of {len(langs_tok)} FLORES-200 languages ranked by resource level{', English first' if include_english else ''} "
                         "(same construction as token-cost-equity)", cg.rename_axis("N").reset_index()).name)
    return {"figures": figs, **res}


if __name__ == "__main__":
    K.main(run)
