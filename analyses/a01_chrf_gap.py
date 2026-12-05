"""1-AUC on chrF++ per model, against cost and against mean quality (FLORES, both directions in one figure)."""
from pathlib import Path

import pandas as pd

from equitylib import compute as C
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
    for x, name, xl, logx, fkey in (
            ("usd_per_1k", "gap_vs_cost", "Cost per 1,000 translations (USD, log scale)", True, "on_cost_frontier"),
            ("mean_chrfpp", "gap_vs_quality", "Mean chrF++ across the 202 languages", False, "on_quality_frontier")):
        fig, ax = P.new_axes((11, 6.4))
        P.scatter_directions(ax, tables, x, "one_minus_auc", flagged=fl, logx=logx, cost_x=logx,
                             frontiers={d: t[fkey] for d, t in tables.items()})
        ax.set_xlabel(xl)
        ax.set_ylabel("1-AUC on chrF++ (lower = more even)")
        ax.set_title("Equity gap vs " + ("cost" if logx else "mean quality") + ", both directions")
        P.direction_legends(ax, models, frontier=True)
        P.dagger_note(fig)
        figs.append(P.save(fig, K.fig_path(out, name)).name)
    return {"figures": figs, "n_models": n_models}


if __name__ == "__main__":
    K.main(run)
