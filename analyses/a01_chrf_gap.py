"""1-AUC on chrF++ per model, against cost and against mean quality (FLORES, both directions)."""
from pathlib import Path

import pandas as pd

from equitylib import compute as C
from equitylib import io, plots as P
from analyses import _common as K


def run(df: pd.DataFrame, out: Path) -> dict:
    figs, n_models = [], {}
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
        dd = t.reset_index()
        lab = K.DIRECTION_LABEL[d]

        fig, ax = P.new_axes()
        P.scatter_models(ax, dd, "usd_per_1k", "one_minus_auc", frontier=dd.on_cost_frontier, logx=True, flagged=fl, cost_x=True,
                         xlabel=f"Cost per 1,000 translations (USD, log scale), {lab}", ylabel="1-AUC on chrF++ (lower = more even)")
        ax.set_title(f"Equity gap vs cost, {lab}")
        P.lab_legend(ax, dd.model, loc="upper right")
        if fl:
            P.dagger_note(fig)
        figs.append(P.save(fig, K.fig_path(out, f"gap_vs_cost{sfx}")).name)

        fig, ax = P.new_axes()
        P.scatter_models(ax, dd, "mean_chrfpp", "one_minus_auc", frontier=dd.on_quality_frontier, flagged=fl,
                         xlabel=f"Mean chrF++ across languages, {lab}", ylabel="1-AUC on chrF++ (lower = more even)")
        ax.set_title(f"Equity gap vs mean quality, {lab}")
        P.lab_legend(ax, dd.model, loc="upper right")
        if fl:
            P.dagger_note(fig)
        figs.append(P.save(fig, K.fig_path(out, f"gap_vs_quality{sfx}")).name)
        n_models[d] = len(t)
    return {"figures": figs, "n_models": n_models}


if __name__ == "__main__":
    K.main(run)
