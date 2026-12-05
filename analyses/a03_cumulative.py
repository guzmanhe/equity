"""Average pass% and 1-AUC2 (pass-rate gap) as languages are added in resource order; pass% vs 1-AUC2."""
from pathlib import Path

import pandas as pd

from equitylib import compute as C
from equitylib import export as X
from equitylib import io, plots as P
from analyses import _common as K


def run(df: pd.DataFrame, out: Path) -> dict:
    w = K.flores(df, "pass_rate_50")
    order = C.language_order(w.index, io.languages(df))
    langs = order.lang.tolist()

    cum_pass = C.cumulative_mean(w, langs) * 100
    cum_gap = C.cumulative_gap(w, langs)             # 1-AUC2 on pass rates (0-1)
    K.save_table(cum_pass.assign(language_added=langs), out, "cumulative_pass_pct")
    K.save_table(cum_gap.assign(language_added=langs), out, "cumulative_auc2")
    X.write_long(X.curve_long(cum_pass, "avg_pass_pct"), out, "avg_pass_flores200_enx")
    X.write_long(X.curve_long(cum_gap, "auc2"), out, "auc2_flores200_enx")
    X.write_long(X.order_long(order), out, "language_order_flores200_enx")

    fig, ax = P.new_axes((11, 6.2))
    P.cumulative_lines(ax, cum_pass, ylabel="Average pass@1 over the first N languages (%)",
                       xlabel="Number of languages in the set (most resourced first)")
    ax.set_title("Average pass% as languages are added")
    p1 = P.save(fig, K.fig_path(out, "cumulative_pass"))

    fig, ax = P.new_axes((11, 6.2))
    P.cumulative_lines(ax, cum_gap, ylabel="1-AUC2: best language's pass rate minus the set's mean (0 to 1)",
                       xlabel="Number of languages in the set (most resourced first)")
    ax.set_title("1-AUC2 (pass-rate gap) as languages are added")
    p2 = P.save(fig, K.fig_path(out, "cumulative_auc2"))

    final = pd.DataFrame({"avg_pass_pct": w.mean() * 100, "one_minus_auc2": C.gap_auc(w), "best_lang_pass": w.max() * 100,
                          "n_langs_pass_zero": (w == 0).sum()}).sort_values("one_minus_auc2")
    final.index.name = "model"
    K.save_table(final, out, "pass_vs_auc2")
    d = final.reset_index()
    fig, ax = P.new_axes()
    P.scatter_models(ax, d, "avg_pass_pct", "one_minus_auc2",
                     frontier=C.pareto_frontier(d, "avg_pass_pct", "one_minus_auc2", x_better="high").to_numpy(),
                     xlabel="Average pass@1 across languages (%)", ylabel="1-AUC2 (lower = more even)")
    ax.set_title("Average pass@1 vs 1-AUC2")
    P.lab_legend(ax, d.model, loc="upper right")
    p3 = P.save(fig, K.fig_path(out, "pass_vs_auc2"))
    return {"figures": [p1.name, p2.name, p3.name], "n_languages": len(langs),
            "spearman_auc2_vs_avg_pass": round(C.spearman(final.one_minus_auc2, final.avg_pass_pct), 3)}


if __name__ == "__main__":
    K.main(run)
