"""Average pass% and pass-rate gap as languages are added in resource order; pass% vs pass-rate gap. Both directions."""
from pathlib import Path

import pandas as pd

from equitylib import compute as C
from equitylib import clear_style as cs
from equitylib import export as X
from equitylib import io, plots as P
from analyses import _common as K


def run(df: pd.DataFrame, out: Path) -> dict:
    figs, n_lang, rho, finals = [], {}, {}, {}
    for d in K.DIRECTIONS:
        w, sfx, fl, lab = K.flores(df, K.PASS_METRIC, d), K.suffix(d), K.flagged(df, d), K.DIRECTION_LABEL[d]
        order = C.language_order(w.index, io.languages(df))
        langs = order.lang.tolist()

        cum_pass = C.cumulative_mean(w, langs) * 100
        cum_gap = C.cumulative_gap(w, langs, anchor=K.ANCHOR)             # pass-rate gap (0-1)
        K.save_table(cum_pass.assign(language_added=langs), out, f"cumulative_pass_pct{sfx}")
        K.save_table(cum_gap.assign(language_added=langs), out, f"cumulative_pass_gap{sfx}")
        X.write_long(X.curve_long(cum_pass, "avg_pass_pct"), out, f"avg_pass_flores200_{K.tag(d)}")
        X.write_long(X.curve_long(cum_gap, "pass_gap"), out, f"pass_gap_flores200_{K.tag(d)}")
        X.write_long(X.order_long(order), out, f"language_order_flores200_{K.tag(d)}")

        keep_c = [m for m in w.columns if m not in fl]
        n_lang[d] = len(langs)
        fig, ax = P.new_axes((cs.DOUBLE, 3.8))
        P.cumulative_lines(ax, cum_pass, ylabel=f"average pass@1 over the first N languages (%)", flagged=fl, shade_until=10, percent=True)
        at10, atN = cum_pass.loc[50, keep_c].median(), cum_pass.iloc[-1][keep_c].median()
        figs.append(P.finish(fig, K.fig_path(out, f"cumulative_pass{sfx}"),
                             f"Adding lower-resourced languages cuts the median model's average pass rate from {at10:.0f}% at 50 languages to {atN:.0f}% at {len(langs)}, {lab}",
                             f"Average pass@1 (pass = sentence chrF++ > {K.PASS_THRESHOLD}) over the first N languages, ranked by resource level, FLORES-200 {lab}",
                             cum_pass.rename_axis("N").reset_index()).name)

        fig, ax = P.new_axes((cs.DOUBLE, 3.8))
        P.cumulative_lines(ax, cum_gap, ylabel="pass-rate gap: mean shortfall below the French pass rate", flagged=fl, shade_until=10)
        g50, gN = cum_gap.loc[50, keep_c].median(), cum_gap.iloc[-1][keep_c].median()
        figs.append(P.finish(fig, K.fig_path(out, f"cumulative_pass_gap{sfx}"),
                             f"The pass-rate gap of the median model grows from {g50:.2f} at 50 languages to {gN:.2f} at {len(langs)}, {lab}",
                             f"Pass-rate gap (pass = sentence chrF++ > {K.PASS_THRESHOLD}) over the first N languages, ranked by resource level, FLORES-200 {lab}; lower = more even",
                             cum_gap.rename_axis("N").reset_index()).name)

        final = pd.DataFrame({"avg_pass_pct": w.mean() * 100, "pass_rate_gap": C.mean_gap(w, anchor=K.ANCHOR), "best_lang_pass": w.max() * 100,
                              "n_langs_pass_zero": (w == 0).sum()}).sort_values("pass_rate_gap")
        final["reproduces_references"] = final.index.isin(fl)
        final["on_frontier"] = K.frontier(final, "avg_pass_pct", "pass_rate_gap", fl, x_better="high")
        final.index.name = "model"
        K.save_table(final, out, f"pass_vs_gap{sfx}")
        finals[d] = final.reset_index()
        rho[d] = round(C.spearman(final.pass_rate_gap, final.avg_pass_pct), 3)
    fig, ax = P.new_axes((cs.DOUBLE, 4.0))
    data = P.scatter_directions(ax, finals, "avg_pass_pct", "pass_rate_gap", flagged=K.flagged(df, "x-en"))
    ax.set_xlabel("average pass@1 over 202 languages (%)")
    ax.set_ylabel("pass-rate gap (lower = more even)")
    figs.append(P.finish(fig, K.fig_path(out, "pass_vs_gap"),
                         f"Models that pass more sentences have smaller pass-rate gaps: rank correlation {rho['en-x']:+.2f} out of English, {rho['x-en']:+.2f} into English",
                         f"Per model: average pass@1 against pass-rate gap (pass = sentence chrF++ > {K.PASS_THRESHOLD}), FLORES-200, both directions; hatched = reproduces the English reference",
                         data).name)
    return {"figures": figs, "n_languages": n_lang, "spearman_pass_gap_vs_avg_pass": rho}


if __name__ == "__main__":
    K.main(run)
