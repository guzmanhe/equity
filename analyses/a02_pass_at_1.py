"""pass@1 (sentence chrF++ above the pass threshold, 60 by default, first sample) distributions across languages, per model, both directions."""
from pathlib import Path

import pandas as pd

from equitylib import compute as C
from equitylib import clear_style as cs
from equitylib import export as X
from equitylib import plots as P
from analyses import _common as K

THRESHOLDS = (30, 40, 50, 54, 60)


def run(df: pd.DataFrame, out: Path) -> dict:
    figs, rho = [], {}
    for d in K.DIRECTIONS:
        w, sfx, fl = K.flores(df, K.PASS_METRIC, d), K.suffix(d), K.flagged(df, d)
        s = C.distribution_summary(w)
        s["n_langs"] = w.notna().sum()
        s["reproduces_references"] = s.index.isin(fl)
        s = s.sort_values("mean", ascending=False)                # as in the report tables
        s.index.name = "model"
        K.save_table(s, out, f"pass_at_1_summary{sfx}")
        X.write_long(X.per_language_long(w, K.PASS_METRIC), out, f"pass_rate_by_language_flores200_{K.tag(d)}")

        fig, ax = P.new_axes((cs.DOUBLE, 4.4))
        P.strip_box(ax, w, order=s.index, flagged=fl, show_mean=True, xlabel=f"per-language pass@1 (share of sentences with chrF++ ≥ {K.PASS_THRESHOLD})")
        zero = int(w.drop(columns=list(fl), errors="ignore").eq(0).sum().max())
        top = s[~s.index.isin(fl)]["median"]
        figs.append(P.finish(fig, K.fig_path(out, f"pass_at_1_distribution{sfx}"),
                             f"The median model passes {top.median():.0%} of sentences in the median language {K.DIRECTION_LABEL[d]}; "
                             f"the best median is {top.max():.0%}",
                             f"Per-language pass@1 for each model, FLORES-200 {K.DIRECTION_LABEL[d]} (pass = sentence chrF++ ≥ {K.PASS_THRESHOLD}, "
                             "first sample); dots = languages, box = middle half, bar = median, diamond = mean; models sorted by mean" + ("; hatched models reproduce the English reference" if fl else ""),
                             w.T.rename_axis("language").reset_index()).name)

        # sensitivity to the threshold: does the model ranking change?
        mean_by_t = pd.DataFrame({t: K.flores(df, f"pass_rate_{t}", d).mean() for t in THRESHOLDS})
        rho[d] = {t: round(C.spearman(mean_by_t[K.PASS_THRESHOLD], mean_by_t[t]), 3) for t in THRESHOLDS}
        K.save_table(mean_by_t.rename(columns=lambda t: f"mean_pass_{t}"), out, f"pass_at_1_threshold_sensitivity{sfx}")
    return {"figures": figs, "rank_corr_vs_main_threshold": rho}


if __name__ == "__main__":
    K.main(run)
