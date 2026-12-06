"""Global-MMLU Lite: accuracy by model and language, accuracy gap, cumulative curve, link to FLORES translation."""
from pathlib import Path

import pandas as pd

from equitylib import compute as C
from equitylib import clear_style as sty
from equitylib import export as X
from equitylib import io, plots as P
from analyses import _common as K


def run(df: pd.DataFrame, out: Path) -> dict:
    acc = io.full_models(io.wide(df, "gmmlu", "accuracy"), min_langs=10)               # rows GMMLU codes
    cs, ca = (io.wide(df, "gmmlu", m).reindex_like(acc) for m in ("acc_cs", "acc_ca"))
    unp = io.wide(df, "gmmlu", "unparseable_rate").reindex_like(acc)
    fmap = io.gmmlu_language_map(df)
    info = io.languages(df)
    order = sorted(acc.index, key=lambda l: info.loc[fmap[l], "cc_spk_rank"])        # resource order (English first)

    fl = io.wide(df, "flores", "chrfpp", "en-x")
    fl.index = fl.index.map(lambda l: l)
    chrf_g = pd.DataFrame({m: {g: fl.loc[fmap[g], m] if fmap[g] in fl.index and m in fl.columns else float("nan")
                               for g in acc.index} for m in acc.columns})
    non_en = [l for l in acc.index if l != "en"]

    t = pd.DataFrame({
        "accuracy": acc.mean(), "accuracy_non_english": acc.loc[non_en].mean(), "english": acc.loc["en"],
        "worst_lang": acc.idxmin(), "worst_acc": acc.min(), "gap": C.mean_gap(acc, anchor=K.GMMLU_ANCHOR),
        "cs_minus_ca": (cs - ca).mean(), "unparseable_rate": unp.mean(),
        "flores_chrfpp_same_langs": chrf_g.loc[non_en].mean(),
        "rank_corr_acc_vs_chrfpp_across_langs": pd.Series({m: C.spearman(acc.loc[non_en, m], chrf_g.loc[non_en, m]) for m in acc.columns}),
    }).sort_values("accuracy", ascending=False)
    t.index.name = "model"
    K.save_table(t, out, "gmmlu_by_model")

    lang_t = pd.DataFrame({"mean_accuracy": acc.mean(axis=1), "min_accuracy": acc.min(axis=1), "max_accuracy": acc.max(axis=1),
                           "flores_code": fmap.reindex(acc.index), "cc_spk_rank": [info.loc[fmap[l], "cc_spk_rank"] for l in acc.index]})
    lang_t = lang_t.sort_values("mean_accuracy")
    lang_t.index.name = "gmmlu_lang"
    K.save_table(lang_t, out, "gmmlu_by_language")

    cum = C.cumulative_mean(acc, order) * 100
    K.save_table(cum.assign(language_added=order), out, "gmmlu_cumulative_accuracy")
    X.write_long(X.curve_long(cum, "avg_accuracy_pct"), out, "accuracy_gmmlu_cumulative")
    acc_f = acc.copy()
    acc_f.index = [fmap[l] for l in acc.index]                     # FLORES code as iso_script
    X.write_long(X.per_language_long(acc_f, "accuracy"), out, "accuracy_by_language_gmmlu")
    figs = []
    fig, ax = P.new_axes((sty.DOUBLE, 3.8))
    P.cumulative_lines(ax, cum, ylabel="average accuracy over the first N languages (%)", xlabel="languages added (English first, then by resource rank)", percent=True)
    figs.append(P.finish(fig, K.fig_path(out, "gmmlu_cumulative_accuracy"),
                         f"Adding lower-resourced languages cuts the median model's average accuracy from {cum.iloc[0].median():.0f}% on English to {cum.iloc[-1].median():.0f}% over {len(order)} languages",
                         "Global-MMLU Lite average accuracy over the first N languages, English first, then ranked by resource level",
                         cum.rename_axis("N").reset_index()).name)

    mat = acc.loc[order, t.index].T * 100
    mat.columns = [str(info.loc[fmap[l], "name"]).split(" (")[0] for l in order]            # language names, in resource order
    fig, ax = P.new_axes((sty.DOUBLE, 4.4))
    P.heatmap(ax, mat, cbar_label="accuracy (%)", vmin=25)
    figs.append(P.finish(fig, K.fig_path(out, "gmmlu_heatmap"),
                         f"Accuracy falls with resource level for most models: the median model scores {mat.iloc[:, 0].median():.0f}% on {mat.columns[0]} and {mat.iloc[:, -1].median():.0f}% on {mat.columns[-1]}",
                         "Global-MMLU Lite accuracy (%) by model (rows, best first) and language (columns, most to least resourced)",
                         mat.rename_axis("model").reset_index()).name)

    d = t.reset_index()
    fig, ax = P.new_axes((sty.SINGLE * 1.6, 3.4))
    data = P.scatter_models(ax, d, "flores_chrfpp_same_langs", "accuracy_non_english", fit=True,
                            xlabel="FLORES English to X mean chrF++ on the same languages", ylabel="Global-MMLU Lite accuracy, non-English (macro)")
    rho_x = C.spearman(t.accuracy_non_english, t.flores_chrfpp_same_langs)
    figs.append(P.finish(fig, K.fig_path(out, "gmmlu_vs_flores"),
                         f"Models that translate better also answer better: rank correlation {rho_x:.2f} across models",
                         "Per model: Global-MMLU Lite accuracy against FLORES-200 English-to-X mean chrF++, on the languages both cover; dotted = linear fit", data).name)
    return {"figures": figs, "cross_model_rank_corr_acc_vs_chrfpp": round(C.spearman(t.accuracy_non_english, t.flores_chrfpp_same_langs), 3),
            "median_within_model_rank_corr": round(t.rank_corr_acc_vs_chrfpp_across_langs.median(), 3),
            "worst_language_overall": lang_t.index[0]}


if __name__ == "__main__":
    K.main(run)
