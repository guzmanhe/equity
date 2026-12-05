#!/usr/bin/env python3
"""Scatter of 1-AUC (equity gap) vs cost per 1,000 translations -> self-contained HTML.
usage: plot_gap_vs_cost.py out/en_x_gap_vs_cost.csv out/gap_vs_cost.html [--direction en-x]"""
import json, sys
import pandas as pd

src, dst = sys.argv[1], sys.argv[2]
direction = sys.argv[sys.argv.index("--direction") + 1] if "--direction" in sys.argv else "en-x"
df = pd.read_csv(src)
df["name"] = df.model_id.str.split("/").str[1]
# Pareto frontier: no other model is both cheaper (or equal) and more even (or equal)
fr = []
for i, r in df.iterrows():
    dom = ((df.usd_per_1k <= r.usd_per_1k) & (df.one_minus_auc <= r.one_minus_auc)
           & ((df.usd_per_1k < r.usd_per_1k) | (df.one_minus_auc < r.one_minus_auc))).any()
    fr.append(not dom)
df["frontier"] = fr
rows = df[["model_id", "name", "usd_per_1k", "one_minus_auc", "mean_score", "best_score", "frontier"]].round(4).to_dict("records")
tpl = open(__file__.replace("plot_gap_vs_cost.py", "gap_vs_cost_template.html")).read()
open(dst, "w").write(tpl.replace("__DATA__", json.dumps(rows)).replace("__DIR__", direction))
print("frontier:", ", ".join(df[df.frontier].sort_values("usd_per_1k").name)); print("wrote", dst)
