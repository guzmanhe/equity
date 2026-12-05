"""pass@1 (sentence chrF++ above a threshold, first sample) distributions across languages, per model."""
from pathlib import Path

import pandas as pd

from equitylib import compute as C
from equitylib import export as X
from equitylib import plots as P
from analyses import _common as K

THRESHOLDS = (30, 40, 50, 60)


def run(df: pd.DataFrame, out: Path) -> dict:
    w = K.flores(df, "pass_rate_50")
    s = C.distribution_summary(w)
    s["n_langs"] = w.notna().sum()
    s = s.sort_values("median", ascending=False)
    s.index.name = "model"
    K.save_table(s, out, "pass_at_1_summary")
    X.write_long(X.per_language_long(w, "pass_rate_50"), out, "pass_rate_by_language_flores200_enx")

    fig, ax = P.new_axes((9.5, 7.0))
    P.strip_box(ax, w, order=s.index, xlabel="Per-language pass@1 (share of sentences with chrF++ > 50)")
    ax.set_title("pass@1 across languages, by model")
    p = P.save(fig, K.fig_path(out, "pass_at_1_distribution"))

    # sensitivity to the threshold: does the model ranking change?
    mean_by_t = pd.DataFrame({t: K.flores(df, f"pass_rate_{t}").mean() for t in THRESHOLDS})
    rho = {t: C.spearman(mean_by_t[50], mean_by_t[t]) for t in THRESHOLDS}
    K.save_table(mean_by_t.rename(columns=lambda t: f"mean_pass_{t}"), out, "pass_at_1_threshold_sensitivity")
    return {"table": "pass_at_1_summary.csv", "figure": p.name, "rank_corr_vs_threshold_50": {t: round(v, 3) for t, v in rho.items()}}


if __name__ == "__main__":
    K.main(run)
