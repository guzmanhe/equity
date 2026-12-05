#!/usr/bin/env python3
"""Average pass% as languages are added, in the token-cost-equity language order.

Language order: cc_spk_rank from github.com/clear-coalition-ai/token-cost-equity
(Common Crawl pages, then speaker count, then script prevalence; rank 1 = most resourced).
For N = 1..K the metric is the mean, over the first N languages, of that model's per-language
pass@1 (share of sentences with chrF++ > THRESH). Each language counts equally.

English (rank 1 in the repo list) is not a target in the English->X run, and ajp_Arab has no
rank in the repo list, so both are dropped; N counts the remaining languages.

usage: pass_vs_languages.py pass_at_1_by_language.csv langinfo.csv out_dir [--thresh 50] [--direction en-x]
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
dropped = sorted(set(pl.lang) - set(info.lang))
order = (info[info.lang.isin(pl.lang)].sort_values("cc_spk_rank").reset_index(drop=True))
order["N"] = order.index + 1
print(f"{len(order)} languages in order; dropped (no rank in repo list): {dropped}")

pl = pl.merge(order[["lang", "N"]], on="lang")
wide = pl.pivot(index="N", columns="model_id", values="pass_rate").sort_index()
curve = wide.expanding().mean() * 100  # NaN-aware: a model missing a language skips it
curve.index.name = "N"
out.mkdir(parents=True, exist_ok=True)
curve.round(3).to_csv(out / "pass_vs_languages.csv")
order[["N", "lang", "name", "cc_spk_rank"]].to_csv(out / "language_order_used.csv", index=False)

final = curve.iloc[-1].sort_values(ascending=False)
print(final.round(1).to_string())
for n in (1, 10, 25, 50, 100, 150, 202):
    if n <= len(curve):
        print(n, "->", curve.loc[n].round(1).describe()[["min", "max"]].tolist())

models = list(curve.columns)
data = {m: [None if pd.isna(v) else round(float(v), 2) for v in curve[m]] for m in models}
langs = [[int(r.N), r.lang, r.name] for r in order.itertuples()]
tpl = Path(__file__).with_name("pass_vs_languages_template.html").read_text()
html = (tpl.replace("__DATA__", json.dumps(data)).replace("__LANGS__", json.dumps(langs))
           .replace("__THRESH__", thresh).replace("__DIR__", direction))
(out / "pass_vs_languages.html").write_text(html)
print("wrote", out / "pass_vs_languages.html")
