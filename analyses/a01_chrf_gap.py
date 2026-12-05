"""1-AUC on chrF++ per model, against cost and against mean quality (FLORES en->X)."""
from pathlib import Path

import pandas as pd

from equitylib import compute as C
from equitylib import io, plots as P
from analyses import _common as K


def run(df: pd.DataFrame, out: Path) -> dict:
    w = K.flores(df, "chrfpp")
    cost = io.select(df, "cost", "usd_per_1k_translations").set_index("model")["value"]
    t = pd.DataFrame({
        "mean_chrfpp": w.mean(), "best_chrfpp": w.max(), "best_lang": C.best_language(w),
        "one_minus_auc": C.gap_auc(w, scale=100), "usd_per_1k": cost.reindex(w.columns)})
    t["on_cost_frontier"] = C.pareto_frontier(t, "usd_per_1k", "one_minus_auc").to_numpy()
    t["on_quality_frontier"] = C.pareto_frontier(t, "mean_chrfpp", "one_minus_auc", x_better="high").to_numpy()
    t = t.sort_values("one_minus_auc")
    t.index.name = "model"
    K.save_table(t, out, "chrf_gap_by_model")
    d = t.reset_index()

    fig, ax = P.new_axes()
    P.scatter_models(ax, d, "usd_per_1k", "one_minus_auc", frontier=d.on_cost_frontier, logx=True,
                     xlabel="Cost per 1,000 translations (USD, log scale)", ylabel="1-AUC on chrF++ (lower = more even)")
    ax.set_title("Equity gap vs cost")
    P.lab_legend(ax, d.model, loc="upper right")
    p1 = P.save(fig, K.fig_path(out, "gap_vs_cost"))

    fig, ax = P.new_axes()
    P.scatter_models(ax, d, "mean_chrfpp", "one_minus_auc", frontier=d.on_quality_frontier,
                     xlabel="Mean chrF++ across languages", ylabel="1-AUC on chrF++ (lower = more even)")
    ax.set_title("Equity gap vs mean quality")
    P.lab_legend(ax, d.model, loc="upper right")
    p2 = P.save(fig, K.fig_path(out, "gap_vs_quality"))
    return {"table": "chrf_gap_by_model.csv", "figures": [p1.name, p2.name], "n_models": len(t)}


if __name__ == "__main__":
    K.main(run)
