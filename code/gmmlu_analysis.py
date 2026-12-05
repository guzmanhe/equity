#!/usr/bin/env python3
"""First-pass analysis of Global-MMLU Lite (23 languages x 400 questions) from fgeval main-2026-11.

Per model: accuracy (macro over languages), equity gap 1-AUC on accuracy, worst language, culturally
sensitive (CS) vs agnostic (CA) gap, and agreement with FLORES en->X chrF++ on the same languages.
Language order for the cumulative curve is the token-cost-equity cc_spk_rank (English = rank 1).

usage: gmmlu_analysis.py mc_by_language.csv mt_by_direction.csv langinfo.csv out_dir
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

mc_path, mt_path, info_path, out = sys.argv[1:5]
out = Path(out)
out.mkdir(parents=True, exist_ok=True)

# GMMLU language -> FLORES-200 code (the Arabic variant is Standard Arabic; Chinese is Simplified)
FLORES = {"ar": "arb_Arab", "bn": "ben_Beng", "cs": "ces_Latn", "cy": "cym_Latn", "de": "deu_Latn",
          "en": "eng_Latn", "es": "spa_Latn", "fr": "fra_Latn", "hi": "hin_Deva", "hu": "hun_Latn",
          "id": "ind_Latn", "it": "ita_Latn", "ja": "jpn_Jpan", "ko": "kor_Hang", "my": "mya_Mymr",
          "or": "ory_Orya", "pt": "por_Latn", "sk": "slk_Latn", "sq": "als_Latn", "sw": "swh_Latn",
          "tg": "tgk_Cyrl", "yo": "yor_Latn", "zh": "zho_Hans"}

mc = pd.read_csv(mc_path)
mc = mc[mc.model_id != "mistralai/mistral-large-4-0"]  # failed its pilot, not scored
mc["flores"] = mc.lang.map(FLORES)
info = pd.read_csv(info_path).drop_duplicates("iso_script").set_index("iso_script")
mc["rank"] = mc.flores.map(info.cc_spk_rank)
mt = pd.read_csv(mt_path).rename(columns={"lang": "flores"})
mc = mc.merge(mt[["model_id", "flores", "chrfpp"]], on=["model_id", "flores"], how="left")
assert mc["rank"].notna().all()

rows = []
for m, g in mc.groupby("model_id"):
    g = g.sort_values("accuracy", ascending=False)
    ne = g[g.lang != "en"]
    best = g.accuracy.max()
    r = dict(model_id=m,
             accuracy=g.accuracy.mean(), accuracy_non_en=ne.accuracy.mean(),
             english=g[g.lang == "en"].accuracy.iloc[0],
             best_lang=g.lang.iloc[0], worst_lang=g.lang.iloc[-1], worst_acc=g.accuracy.min(),
             one_minus_auc=(best - g.accuracy).mean(),               # on a 0-1 scale
             en_minus_non_en=g[g.lang == "en"].accuracy.iloc[0] - ne.accuracy.mean(),
             cs=g.acc_cs.mean(), ca=g.acc_ca.mean(), cs_minus_ca=(g.acc_cs - g.acc_ca).mean(),
             unparseable=g.unparseable_rate.mean(),
             flores_chrfpp_same_langs=ne.chrfpp.mean(),
             # rank correlation across the 22 non-English languages: knowledge vs translation
             rho_vs_flores=ne.accuracy.rank().corr(ne.chrfpp.rank()))
    rows.append(r)
res = pd.DataFrame(rows).sort_values("accuracy", ascending=False).reset_index(drop=True)
res.round(4).to_csv(out / "gmmlu_by_model.csv", index=False)

# cumulative accuracy as languages are added in resource order
wide = mc.pivot(index="rank", columns="model_id", values="accuracy").sort_index()
curve = wide.expanding().mean()
curve.index = range(1, len(curve) + 1)
curve.index.name = "N"
order = mc.drop_duplicates("lang").sort_values("rank")[["lang", "flores", "rank"]].reset_index(drop=True)
order.index += 1
curve.round(4).to_csv(out / "gmmlu_cumulative_accuracy.csv")
order.to_csv(out / "gmmlu_language_order.csv")

# per-language difficulty (mean over models)
lang = (mc.groupby("lang").agg(acc=("accuracy", "mean"), worst_model=("accuracy", "min"), best_model=("accuracy", "max"),
                               flores_chrfpp=("chrfpp", "mean"), rank=("rank", "first")).sort_values("acc"))
lang.round(3).to_csv(out / "gmmlu_by_language.csv")

pd.set_option("display.width", 250)
print("MODELS (accuracy macro over 23 languages; 1-AUC on a 0-1 scale)")
print(res[["model_id", "accuracy", "accuracy_non_en", "english", "worst_lang", "worst_acc", "one_minus_auc", "cs_minus_ca", "unparseable", "rho_vs_flores"]].round(3).to_string(index=False))
print("\nLANGUAGES (mean over 16 models)")
print(lang.round(3).to_string())
print("\ncumulative accuracy at N =", [1, 5, 10, 15, 23])
print(curve.loc[[1, 5, 10, 15, 23]].round(3).T.to_string())
print("\ncross-model: accuracy vs FLORES mean chrF++ (same 22 langs), Spearman:",
      round(res.accuracy_non_en.rank().corr(res.flores_chrfpp_same_langs.rank()), 2))
print("cross-model: 1-AUC(accuracy) vs accuracy, Spearman:", round(res.one_minus_auc.rank().corr(res.accuracy.rank()), 2))
print("median per-model rho (knowledge vs translation across languages):", round(res.rho_vs_flores.median(), 2))
