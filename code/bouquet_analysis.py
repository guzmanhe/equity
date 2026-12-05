#!/usr/bin/env python3
"""First-pass analysis of the Bouquet mt_benchmark_micro scores (facebook/bouquet Space, 10 models).

Each model has 1,062 language pairs with n = 1 sentence per pair (so single-pair scores are noisy and only
aggregates are meaningful). Columns: chrfpp (0-100, higher better), metricx (0-25, LOWER better),
glotlid_score (0-1, language-ID confidence on the target, higher better), glotlid_x_metricx (0-1 composite).
Pairs are into English (x->eng), out of English (eng->x), or between two other languages.

usage: bouquet_analysis.py bouquet_dir fgeval_mt_by_direction.csv out_dir
"""
import glob
import os
import sys
from pathlib import Path

import pandas as pd

bdir, mt_path, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)

d = pd.concat([pd.read_csv(f).assign(model=os.path.basename(os.path.dirname(f)).replace("__default", ""))
               for f in sorted(glob.glob(f"{bdir}/*/scores.csv"))], ignore_index=True)
d["direction"] = "other-to-other"
d.loc[d.tgt_lang == "eng_Latn", "direction"] = "x->eng"
d.loc[d.src_lang == "eng_Latn", "direction"] = "eng->x"
d["pass50"] = d.chrfpp > 50

pd.set_option("display.width", 250)
print(f"{d.model.nunique()} models, {d[['src_lang', 'tgt_lang']].drop_duplicates().shape[0]} pairs each, "
      f"{pd.concat([d.src_lang, d.tgt_lang]).nunique()} language codes")
print(d[d.model == d.model.iloc[0]].direction.value_counts().to_dict())

m = (d.groupby("model").agg(chrfpp=("chrfpp", "mean"), metricx=("metricx", "mean"), glotlid=("glotlid_score", "mean"),
                            composite=("glotlid_x_metricx", "mean"), pass50=("pass50", "mean")))
print("\nMODEL MEANS (all 1,062 pairs)"); print(m.sort_values("composite", ascending=False).round(3).to_string())
m.round(4).to_csv(out / "bouquet_by_model.csv")

bd = d.groupby(["model", "direction"]).agg(chrfpp=("chrfpp", "mean"), metricx=("metricx", "mean"),
                                           glotlid=("glotlid_score", "mean"), pass50=("pass50", "mean")).reset_index()
bd.round(4).to_csv(out / "bouquet_by_model_direction.csv", index=False)
print("\nCHRF++ BY DIRECTION"); print(bd.pivot(index="model", columns="direction", values="chrfpp").round(1).to_string())
print("\nMETRICX BY DIRECTION (lower is better)"); print(bd.pivot(index="model", columns="direction", values="metricx").round(2).to_string())
print("\nGLOTLID BY DIRECTION"); print(bd.pivot(index="model", columns="direction", values="glotlid").round(2).to_string())

print("\nMETRIC AGREEMENT (Spearman over all model x pair rows)")
r = d[["chrfpp", "metricx", "glotlid_score", "glotlid_x_metricx"]].corr(method="spearman").round(2); print(r.to_string())
print("share of rows with GlotLID < 0.5 (target text not identified as the intended language):",
      round((d.glotlid_score < 0.5).mean(), 3), "| by direction:", d.groupby("direction").glotlid_score.apply(lambda s: round((s < .5).mean(), 3)).to_dict())

# paired direction asymmetry by language, per model: x->eng minus eng->x on the same language
a = d[d.direction == "x->eng"].assign(lang=lambda x: x.src_lang)[["model", "lang", "chrfpp", "metricx"]]
b = d[d.direction == "eng->x"].assign(lang=lambda x: x.tgt_lang)[["model", "lang", "chrfpp", "metricx"]]
p = a.merge(b, on=["model", "lang"], suffixes=("_in", "_out"))
p["gap_chrf"] = p.chrfpp_in - p.chrfpp_out
p["gap_mx"] = p.metricx_out - p.metricx_in  # positive = better into English
g = p.groupby("model").agg(n_langs=("lang", "nunique"), chrf_into=("chrfpp_in", "mean"), chrf_out=("chrfpp_out", "mean"),
                           gap_chrf=("gap_chrf", "mean"), share_langs_better_into=("gap_chrf", lambda s: (s > 0).mean()))
print("\nINTO vs OUT OF ENGLISH, paired by language"); print(g.round(2).to_string())
g.round(3).to_csv(out / "bouquet_direction_gap.csv")

# language difficulty, averaged over models, by direction (target language for eng->x, source for x->eng)
for dirn, col in (("eng->x", "tgt_lang"), ("x->eng", "src_lang")):
    l = (d[d.direction == dirn].groupby(col).agg(chrfpp=("chrfpp", "mean"), composite=("glotlid_x_metricx", "mean"),
                                                glotlid=("glotlid_score", "mean"), models=("model", "nunique")))
    l.sort_values("chrfpp").round(3).to_csv(out / f"bouquet_language_{dirn.replace('>', '')}.csv")
    print(f"\n{dirn}: {len(l)} languages; chrF++ across languages (mean over models): min {l.chrfpp.min():.1f}, "
          f"p10 {l.chrfpp.quantile(.1):.1f}, median {l.chrfpp.median():.1f}, p90 {l.chrfpp.quantile(.9):.1f}, max {l.chrfpp.max():.1f}; "
          f"{(l.chrfpp > 50).mean():.0%} of languages above 50")

# cross-check with our FLORES scores on the models in both (gemini-4-argon, muse-wonder), eng->x only
mt = pd.read_csv(mt_path)
for bm, fm in (("gemini-4-argon", "google/gemini-4-argon"), ("muse-wonder-1.0", "meta/muse-wonder")):
    bb = d[(d.model == bm) & (d.direction == "eng->x")][["tgt_lang", "chrfpp"]].rename(columns={"tgt_lang": "lang", "chrfpp": "bouquet"})
    ff = mt[mt.model_id == fm][["lang", "chrfpp"]].rename(columns={"chrfpp": "flores"})
    j = bb.merge(ff, on="lang")
    print(f"\nBouquet vs our FLORES, {bm}: {len(j)} shared eng->x languages; Spearman {j.bouquet.rank().corr(j.flores.rank()):.2f}; "
          f"mean bouquet {j.bouquet.mean():.1f} vs flores {j.flores.mean():.1f}")
    j.to_csv(out / f"bouquet_vs_flores_{bm}.csv", index=False)
