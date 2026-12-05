#!/usr/bin/env python3
"""1-AUC2: equity gap measured on pass rates, as languages are added.

For a model and a set S of languages (the first N in the token-cost-equity cc_spk_rank order):
    p(l)     = pass@1 of the model on language l (share of sentences with chrF++ > THRESH)
    best(S)  = max over l in S of p(l)
    delta(l) = best(S) - p(l)
    1-AUC2(S) = mean over l in S of delta(l)  =  best(S) - mean_S p(l)
0 means the model passes equally often on every language in the set; larger means more uneven.
Pass rates are on a 0-1 scale, so 1-AUC2 is too. English and ajp_Arab are dropped (see pass_vs_languages.py).

usage: auc2_vs_languages.py pass_at_1_by_language.csv langinfo.csv out_dir [--thresh 50] [--direction en-x]
"""
import json
import sys
from pathlib import Path

import pandas as pd

pl_path, info_path, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
thresh, direction = arg("--thresh", "50"), arg("--direction", "en-x")

pl = pd.read_csv(pl_path)
info = (pd.read_csv(info_path).drop_duplicates("iso_script")
          [["iso_script", "name", "cc_spk_rank"]].rename(columns={"iso_script": "lang"}))
order = info[info.lang.isin(pl.lang)].sort_values("cc_spk_rank").reset_index(drop=True)
order["N"] = order.index + 1
pl = pl.merge(order[["lang", "N"]], on="lang")
wide = pl.pivot(index="N", columns="model_id", values="pass_rate").sort_index()

best = wide.expanding().max()
mean = wide.expanding().mean()
curve = best - mean            # 1-AUC2 for the first N languages
curve.index.name = "N"
out.mkdir(parents=True, exist_ok=True)
curve.round(4).to_csv(out / "auc2_vs_languages.csv")

final = curve.iloc[-1].sort_values()
print(f"{len(order)} languages. 1-AUC2 over all (lower = more even):")
print(final.round(3).to_string())
fixed = wide.max() - wide.mean()
print("\nfixed-best variant (best over all languages) equals the full-set value:",
      bool((fixed.round(6) == curve.iloc[-1].round(6)).all()))
print("\nbest-language pass rate (all languages):", wide.max().round(2).to_dict())

models = list(curve.columns)
data = {m: [None if pd.isna(v) else round(float(v), 4) for v in curve[m]] for m in models}
langs = [[int(r.N), r.lang, r.name] for r in order.itertuples()]
tpl = Path(__file__).with_name("auc2_vs_languages_template.html").read_text()
html = (tpl.replace("__DATA__", json.dumps(data)).replace("__LANGS__", json.dumps(langs))
           .replace("__THRESH__", thresh).replace("__DIR__", direction))
(out / "auc2_vs_languages.html").write_text(html)
print("wrote", out / "auc2_vs_languages.html")
