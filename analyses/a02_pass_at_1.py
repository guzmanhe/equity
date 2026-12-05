"""pass@1 (sentence chrF++ above the pass threshold, 60 by default, first sample) distributions across languages, per model, both directions."""
from pathlib import Path

import pandas as pd

from equitylib import compute as C
from equitylib import export as X
from equitylib import plots as P
from analyses import _common as K

THRESHOLDS = (30, 40, 50, 60)


def run(df: pd.DataFrame, out: Path) -> dict:
    figs, rho = [], {}
    for d in K.DIRECTIONS:
        w, sfx, fl = K.flores(df, K.PASS_METRIC, d), K.suffix(d), K.flagged(df, d)
        s = C.distribution_summary(w)
        s["n_langs"] = w.notna().sum()
        s["reproduces_references"] = s.index.isin(fl)
        s = s.sort_values("median", ascending=False)
        s.index.name = "model"
        K.save_table(s, out, f"pass_at_1_summary{sfx}")
        X.write_long(X.per_language_long(w, K.PASS_METRIC), out, f"pass_rate_by_language_flores200_{K.tag(d)}")

        fig, ax = P.new_axes((9.5, 7.0))
        P.strip_box(ax, w, order=s.index, flagged=fl, xlabel=f"Per-language pass@1 (share of sentences with chrF++ > {K.PASS_THRESHOLD})")
        ax.set_title(f"pass@1 across languages, by model: {K.DIRECTION_LABEL[d]}")
        if fl:
            P.dagger_note(fig)
        figs.append(P.save(fig, K.fig_path(out, f"pass_at_1_distribution{sfx}")).name)

        # sensitivity to the threshold: does the model ranking change?
        mean_by_t = pd.DataFrame({t: K.flores(df, f"pass_rate_{t}", d).mean() for t in THRESHOLDS})
        rho[d] = {t: round(C.spearman(mean_by_t[K.PASS_THRESHOLD], mean_by_t[t]), 3) for t in THRESHOLDS}
        K.save_table(mean_by_t.rename(columns=lambda t: f"mean_pass_{t}"), out, f"pass_at_1_threshold_sensitivity{sfx}")
    return {"figures": figs, "rank_corr_vs_main_threshold": rho}


if __name__ == "__main__":
    K.main(run)
