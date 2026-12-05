#!/usr/bin/env python3
"""pass@1 distributions per model.

A sentence passes if its sentence-level chrF++ is > THRESH (default 50, i.e. 0.5 on a 0-1 scale).
pass@1 uses only the first sample of each sentence (repeat_idx == 0).
For every (model, language) the pass rate is passes / scored sentences (about 100).
The plot shows, per model, the distribution of those per-language pass rates.

usage: pass_at_1.py output_features.parquet out_dir [--thresh 50] [--direction en-x]
"""
import json
import sys
from pathlib import Path

import pandas as pd

src, out = sys.argv[1], Path(sys.argv[2])
arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
thresh = float(arg("--thresh", 50))
direction = arg("--direction", "en-x")
min_langs = 50

d = pd.read_parquet(src, columns=["model_id", "task", "lang", "item_id", "repeat_idx", "sent_chrfpp"])
d = d[(d.task == "flores") & (d.repeat_idx == 0)].copy()
d["pass"] = d.sent_chrfpp > thresh

pl = (d.groupby(["model_id", "lang"])
        .agg(n=("pass", "size"), passes=("pass", "sum")).reset_index())
pl["pass_rate"] = pl.passes / pl.n
nl = pl.groupby("model_id").lang.nunique()
pl = pl[pl.model_id.map(nl) >= min_langs]

summ = pl.groupby("model_id").pass_rate.describe(percentiles=[.25, .5, .75])[["25%", "50%", "75%", "min", "max"]]
summ["mean"] = pl.groupby("model_id").pass_rate.mean()
summ["overall_pass_at_1"] = d[d.model_id.isin(summ.index)].groupby("model_id")["pass"].mean()
summ["n_langs"] = pl.groupby("model_id").lang.nunique()
summ["n_sentences"] = pl.groupby("model_id").n.sum()
summ["langs_pass_rate_zero"] = pl[pl.pass_rate == 0].groupby("model_id").size().reindex(summ.index).fillna(0).astype(int)
summ = summ.sort_values("50%", ascending=False)

out.mkdir(parents=True, exist_ok=True)
pl.to_csv(out / "pass_at_1_by_language.csv", index=False)
summ.round(4).to_csv(out / "pass_at_1_summary.csv")
print(f"threshold: sentence chrF++ > {thresh}")
print(summ.round(3).to_string())

order = list(summ.index)
rows = [[order.index(r.model_id), r.lang, round(r.pass_rate, 3), int(r.n)] for r in pl.itertuples()]
stats = {m: {k: round(float(v), 4) for k, v in summ.loc[m].items()} for m in order}
tpl = Path(__file__).with_name("pass_at_1_template.html").read_text()
html = (tpl.replace("__ROWS__", json.dumps(rows)).replace("__MODELS__", json.dumps(order))
           .replace("__STATS__", json.dumps(stats)).replace("__THRESH__", str(int(thresh)))
           .replace("__DIR__", direction))
(out / "pass_at_1.html").write_text(html)
print("wrote", out / "pass_at_1.html")
