"""Average pass% and 1-AUC2 (pass-rate gap) as languages are added in resource order; pass% vs 1-AUC2. Both directions."""
from pathlib import Path

import pandas as pd

from equitylib import compute as C
from equitylib import export as X
from equitylib import io, plots as P
from analyses import _common as K


def run(df: pd.DataFrame, out: Path) -> dict:
    figs, n_lang, rho = [], {}, {}
    for d in K.DIRECTIONS:
        w, sfx, fl, lab = K.flores(df, "pass_rate_50", d), K.suffix(d), K.flagged(df, d), K.DIRECTION_LABEL[d]
        order = C.language_order(w.index, io.languages(df))
        langs = order.lang.tolist()

        cum_pass = C.cumulative_mean(w, langs) * 100
        cum_gap = C.cumulative_gap(w, langs)             # 1-AUC2 on pass rates (0-1)
        K.save_table(cum_pass.assign(language_added=langs), out, f"cumulative_pass_pct{sfx}")
        K.save_table(cum_gap.assign(language_added=langs), out, f"cumulative_auc2{sfx}")
        X.write_long(X.curve_long(cum_pass, "avg_pass_pct"), out, f"avg_pass_flores200_{K.tag(d)}")
        X.write_long(X.curve_long(cum_gap, "auc2"), out, f"auc2_flores200_{K.tag(d)}")
        X.write_long(X.order_long(order), out, f"language_order_flores200_{K.tag(d)}")

        fig, ax = P.new_axes((11, 6.2))
        P.cumulative_lines(ax, cum_pass, ylabel="Average pass@1 over the first N languages (%)", flagged=fl,
                           xlabel="Number of languages in the set (most resourced first)")
        ax.set_title(f"Average pass% as languages are added, {lab}")
        if fl:
            P.dagger_note(fig)
        figs.append(P.save(fig, K.fig_path(out, f"cumulative_pass{sfx}")).name)

        fig, ax = P.new_axes((11, 6.2))
        P.cumulative_lines(ax, cum_gap, ylabel="1-AUC2: best language's pass rate minus the set's mean (0 to 1)", flagged=fl,
                           xlabel="Number of languages in the set (most resourced first)")
        ax.set_title(f"1-AUC2 (pass-rate gap) as languages are added, {lab}")
        if fl:
            P.dagger_note(fig)
        figs.append(P.save(fig, K.fig_path(out, f"cumulative_auc2{sfx}")).name)

        final = pd.DataFrame({"avg_pass_pct": w.mean() * 100, "one_minus_auc2": C.gap_auc(w), "best_lang_pass": w.max() * 100,
                              "n_langs_pass_zero": (w == 0).sum()}).sort_values("one_minus_auc2")
        final["reproduces_references"] = final.index.isin(fl)
        final.index.name = "model"
        K.save_table(final, out, f"pass_vs_auc2{sfx}")
        dd = final.reset_index()
        fig, ax = P.new_axes()
        P.scatter_models(ax, dd, "avg_pass_pct", "one_minus_auc2", flagged=fl,
                         frontier=K.frontier(final, "avg_pass_pct", "one_minus_auc2", fl, x_better="high"),
                         xlabel=f"Average pass@1 across languages (%), {lab}", ylabel="1-AUC2 (lower = more even)")
        ax.set_title(f"Average pass@1 vs 1-AUC2, {lab}")
        P.lab_legend(ax, dd.model, loc="upper right")
        if fl:
            P.dagger_note(fig)
        figs.append(P.save(fig, K.fig_path(out, f"pass_vs_auc2{sfx}")).name)
        n_lang[d] = len(langs)
        rho[d] = round(C.spearman(final.one_minus_auc2, final.avg_pass_pct), 3)
    return {"figures": figs, "n_languages": n_lang, "spearman_auc2_vs_avg_pass": rho}


if __name__ == "__main__":
    K.main(run)
