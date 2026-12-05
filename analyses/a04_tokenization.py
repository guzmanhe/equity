"""Tokenization equity (Gini and max/min of per-language token counts) against performance equity (1-AUC2)."""
from pathlib import Path

import pandas as pd

from equitylib import compute as C
from equitylib import io, plots as P
from analyses import _common as K


def run(df: pd.DataFrame, out: Path) -> dict:
    pass_w = K.flores(df, "pass_rate_50")
    langs = list(pass_w.index)
    tokens = io.wide(df, "tokens", "token_count").reindex(langs)                  # rows languages, columns tokenizers
    tmap = io.tokenizer_map(df).reindex(pass_w.columns)

    tok = pd.DataFrame({"token_gini": tokens.apply(C.gini), "token_max_min": tokens.apply(C.max_min_ratio)})
    t = tmap.join(tok, on="tokenizer")
    t["one_minus_auc2"] = C.gap_auc(pass_w)
    t["avg_pass_pct"] = pass_w.mean() * 100
    t = t.sort_values("token_gini")
    t.index.name = "model"
    K.save_table(t, out, "tokenization_vs_performance")

    rows = []
    for label, sub in (("all models", t), ("exact tokenizer matches", t[t.match == "exact"])):
        for x in ("token_gini", "token_max_min"):
            rows.append(dict(models=label, n=len(sub), token_metric=x,
                             spearman_with_auc2=C.spearman(sub[x], sub.one_minus_auc2),
                             pearson_with_auc2=sub[x].corr(sub.one_minus_auc2),
                             spearman_with_avg_pass=C.spearman(sub[x], sub.avg_pass_pct)))
    corr = pd.DataFrame(rows)
    K.save_table(corr, out, "tokenization_correlations", index=False)

    figs = []
    d = t.reset_index()
    for x, name, xl in (("token_gini", "tokenization_gini_vs_auc2", "Tokenization equity: Gini of per-language token counts"),
                        ("token_max_min", "tokenization_maxmin_vs_auc2", "Tokenization equity: max/min ratio of per-language token counts")):
        fig, ax = P.new_axes()
        P.scatter_models(ax, d, x, "one_minus_auc2", hollow=(d.match == "proxy"), fit=True, xlabel=xl,
                         ylabel="Performance equity: 1-AUC2 (lower = more even)")
        ax.set_title("Tokenization equity vs performance equity")
        P.lab_legend(ax, d.model, loc="upper left")
        ax.text(0.99, 0.02, "hollow = proxy tokenizer (related model); dotted = linear fit", transform=ax.transAxes,
                ha="right", fontsize=8.5, color=P.MUTE)
        figs.append(P.save(fig, K.fig_path(out, name)).name)

    # token-cost-equity style curve: Gini of token counts as languages are added
    cg = C.cumulative_stat(tokens, langs, C.gini)
    fig, ax = P.new_axes((11, 6.2))
    P.cumulative_lines(ax, cg, ylabel="Gini of token counts over the first N languages",
                       xlabel="Number of languages in the set (most resourced first)")
    ax.set_title("Tokenization Gini as languages are added")
    figs.append(P.save(fig, K.fig_path(out, "tokenization_gini_cumulative")).name)
    return {"figures": figs, "spearman_gini_vs_auc2_all": round(corr.iloc[0].spearman_with_auc2, 3),
            "spearman_gini_vs_auc2_exact": round(corr.iloc[2].spearman_with_auc2, 3)}


if __name__ == "__main__":
    K.main(run)
