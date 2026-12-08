"""Bouquet micro (facebook/bouquet): scores by direction, metric agreement, cumulative pass% with a combined
language order, and a cross-check against our FLORES scores. One sentence per pair, so only aggregates are reliable."""
from pathlib import Path

import pandas as pd

from equitylib import compute as C
from equitylib import clear_style as cs
from equitylib import export as X
from equitylib import io, plots as P
from analyses import _common as K

THRESH = K.PASS_THRESHOLD


def run(df: pd.DataFrame, out: Path) -> dict:
    b = io.select(df, "bouquet")
    info = io.languages(df)
    metrics = ["chrfpp", "metricx", "glotlid_score", "glotlid_x_metricx"]
    wide_rows = b.pivot_table(index=["model", "direction", "src_lang", "tgt_lang"], columns="metric", values="value").reset_index()
    wide_rows["pass"] = (wide_rows.chrfpp >= THRESH).astype(float)

    by_dir = wide_rows.groupby(["model", "direction"])[metrics + ["pass"]].mean()
    by_dir.columns = [c if c != "pass" else f"pass_chrfpp_{THRESH}" for c in by_dir.columns]
    K.save_table(by_dir, out, "bouquet_by_model_direction")
    overall = wide_rows.groupby("model")[metrics + ["pass"]].mean().sort_values("glotlid_x_metricx", ascending=False)
    K.save_table(overall, out, "bouquet_by_model")
    agree = wide_rows[metrics].corr(method="spearman")
    K.save_table(agree, out, "bouquet_metric_agreement")

    # into vs out of English, paired by language
    xe = io.wide(df, "bouquet", "chrfpp", "x-eng")
    ex = io.wide(df, "bouquet", "chrfpp", "eng-x")
    common = xe.index.intersection(ex.index)
    gap = pd.DataFrame({"chrf_into_english": xe.loc[common].mean(), "chrf_out_of_english": ex.loc[common].mean()})
    gap["gap"] = gap.chrf_into_english - gap.chrf_out_of_english
    gap["share_langs_better_into"] = (xe.loc[common] > ex.loc[common]).mean()
    K.save_table(gap.sort_values("gap", ascending=False), out, "bouquet_direction_gap")

    # cumulative pass% with the combined order: ranked languages first (exact + near matches), then A to Z
    figs, summary = [], {}
    for direction, label in (("x-eng", "Into English (x to eng)"), ("eng-x", "Out of English (eng to x)")):
        w = io.wide(df, "bouquet", "chrfpp", direction)
        passes = (w >= THRESH).where(w.notna()) * 100.0
        order = C.language_order(w.index, info, near=True)
        n_ranked = int((order.match_type != "none").sum())
        curve = C.cumulative_mean(passes, order.lang.tolist())
        K.save_table(order, out, f"bouquet_language_order_{direction}", index=False)
        X.write_long(X.order_long(order), out, f"language_order_bouquet_{direction.replace('-', '')}")
        X.write_long(X.curve_long(curve, "avg_pass_pct"), out, f"avg_pass_bouquet_{direction.replace('-', '')}")
        K.save_table(curve.assign(language_added=order.lang.tolist()), out, f"bouquet_cumulative_{direction}")
        fig, ax = P.new_axes((cs.DOUBLE, 3.8))
        P.cumulative_lines(ax, curve, shade_until=10, vline=n_ranked, vline_label="unranked languages, A to Z",
                           ylabel=f"share of the first N languages with chrF++ ≥ {THRESH} (%)", xlabel="languages added (ranked first, then unranked A to Z)", percent=True)
        figs.append(P.finish(fig, K.fig_path(out, f"bouquet_cumulative_{direction.replace('-', '')}"),
                             f"{'Into' if direction == 'x-eng' else 'Out of'} English the median model passes {curve.iloc[-1].median():.0f}% of Bouquet's {len(order)} languages and {curve.loc[min(50, len(curve))].median():.0f}% of the first 50",
                             f"Bouquet micro: share of the first N language pairs with chrF++ ≥ {THRESH}, {label.lower()}; one sentence per pair, so read the aggregate, not single steps",
                             curve.rename_axis("N").reset_index()).name)
        summary[direction] = {"languages": len(order), "ranked": n_ranked,
                              "exact": int((order.match_type == "exact").sum()), "near": int((order.match_type == "near").sum())}

    # cross-check with our FLORES scores on the models both benchmarks cover, in both directions
    rows = []
    for bdir, fdir in (("eng-x", "en-x"), ("x-eng", "x-en")):
        bw, fw = io.wide(df, "bouquet", "chrfpp", bdir), io.wide(df, "flores", "chrfpp", fdir)
        for bm, fm in io.bouquet_aliases(df).items():       # models present in both benchmarks (data/model_aliases.csv)
            j = pd.concat([bw[bm].rename("bouquet"), fw[fm].rename("flores")], axis=1, join="inner").dropna()
            rows.append(dict(direction=fdir, bouquet_model=bm, fgeval_model=fm, shared_languages=len(j), rank_corr=C.spearman(j.bouquet, j.flores),
                             mean_bouquet=j.bouquet.mean(), mean_flores=j.flores.mean()))
    K.save_table(pd.DataFrame(rows), out, "bouquet_vs_flores_crosscheck", index=False)
    return {"figures": figs, "languages": summary, "crosscheck_rank_corr": {f"{r['direction']} {r['bouquet_model']}": round(r["rank_corr"], 2) for r in rows}}


if __name__ == "__main__":
    K.main(run)
