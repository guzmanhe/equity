"""1-AUC on chrF++ per model, against cost and against mean quality (FLORES, both directions in one figure)."""
from pathlib import Path

import pandas as pd

from equitylib import compute as C
from equitylib import clear_style as cs
from equitylib import io, plots as P
from analyses import _common as K


def run(df: pd.DataFrame, out: Path) -> dict:
    tables, n_models = {}, {}
    for d in K.DIRECTIONS:
        w, sfx, fl = K.flores(df, "chrfpp", d), K.suffix(d), K.flagged(df, d)
        cost = io.select(df, "cost", "usd_per_1k_translations", d).set_index("model")["value"]
        t = pd.DataFrame({
            "mean_chrfpp": w.mean(), "best_chrfpp": w.max(), "best_lang": C.best_language(w),
            "one_minus_auc": C.gap_auc(w, scale=100), "usd_per_1k": cost.reindex(w.columns)})
        t["reproduces_references"] = t.index.isin(fl)
        t["on_cost_frontier"] = K.frontier(t, "usd_per_1k", "one_minus_auc", fl)
        t["on_quality_frontier"] = K.frontier(t, "mean_chrfpp", "one_minus_auc", fl, x_better="high")
        t = t.sort_values("one_minus_auc")
        t.index.name = "model"
        K.save_table(t, out, f"chrf_gap_by_model{sfx}")
        tables[d] = t.reset_index()
        n_models[d] = len(t)
    fl = K.flagged(df, "x-en")
    models = tables["en-x"].model

    figs = []
    ind = {d: t.set_index("model") for d, t in tables.items()}
    for x, name, xl, logx, fkey, what in (
            ("usd_per_1k", "gap_vs_cost", "cost per 1,000 translations (USD)", True, "on_cost_frontier", "cost"),
            ("mean_chrfpp", "gap_vs_quality", "mean chrF++ over 202 languages", False, "on_quality_frontier", "mean quality")):
        r = {d: K.rho_excl(ind[d], x, "one_minus_auc", fl if d == "x-en" else None) for d in K.DIRECTIONS}
        fig, ax = P.new_axes((cs.DOUBLE, 4.0))
        data = P.scatter_directions(ax, tables, x, "one_minus_auc", flagged=fl, logx=logx, cost_x=logx,
                                    frontiers={d: t[fkey] for d, t in tables.items()}, connect="line")
        ax.set_xlabel(xl)
        ax.set_ylabel("language gap, 1-AUC on chrF++ (lower = more even)")
        figs.append(P.finish(fig, K.fig_path(out, name),
                             f"Rank correlation between {what} and the language gap: {r['en-x']:+.2f} out of English, {r['x-en']:+.2f} into English",
                             "Per model: 1-AUC on chrF++ (mean over languages of best-language score minus the language's score, scaled to 0-1) "
                             f"against {what}, FLORES-200, both directions; ring = frontier; hatched = reproduces the English reference "
                             "(left out of the correlation)", data).name)
    return {"figures": figs, "n_models": n_models}


if __name__ == "__main__":
    K.main(run)
