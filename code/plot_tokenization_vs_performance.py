#!/usr/bin/env python3
"""usage: plot_tokenization_vs_performance.py in.csv out.html [--direction en-x] [--metric gini|max_min] [--y auc2|chrf_ratio|err_ratio --scores mt_by_direction.csv]
Plots tokenization equity (x) against performance equity 1-AUC2 (y)."""
import json
import sys

import pandas as pd

src, dst = sys.argv[1], sys.argv[2]
arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
direction, metric = arg("--direction", "en-x"), arg("--metric", "gini")
yvar, scores = arg("--y", "auc2"), arg("--scores", None)

df = pd.read_csv(src)
df["name"] = df.model_id.str.split("/").str[1]
if yvar in ("chrf_ratio", "err_ratio"):
    f = pd.read_csv(scores)
    f = f[f.lang != "ajp_Arab"]
    if yvar == "chrf_ratio":
        g = f.groupby("model_id").chrfpp
        df["chrf_ratio"] = df.model_id.map(g.max() / g.min()).round(2)
    else:  # max/min of the error 1 - chrF++/100 = (1 - worst) / (1 - best); chrF++ is on a 0-100 scale
        g = (1 - f.chrfpp / 100).groupby(f.model_id)
        df["chrf_ratio"] = df.model_id.map(g.max() / g.min()).round(3)
rows = (df[["model_id", "name", "tokenizer", "match", "token_gini", "token_max_min", "one_minus_auc2", "avg_pass"] + (["chrf_ratio"] if yvar in ("chrf_ratio", "err_ratio") else [])]
        .rename(columns={"one_minus_auc2": "one_minus_auc"}).to_dict("records"))
tpl = open(__file__.replace("plot_tokenization_vs_performance.py", "tokenization_vs_performance_template.html")).read()

if metric == "max_min":
    # swap the x variable from the Gini to the max/min token-count ratio
    R = [
        ("<title>Tokenization equity vs performance equity</title>", "<title>Max/min token ratio vs performance equity</title>"),
        ("<h1>Tokenization equity vs performance equity</h1>", "<h1>Max/min token ratio vs performance equity</h1>"),
        ("Left = tokens are spread more evenly across languages (lower Gini of token counts)",
         "Left = the same text costs a similar number of tokens in every language (lower max/min ratio of token counts)"),
        ("const x0=0.14,x1=0.36,y0=0.50,y1=0.68;", "const x0=4,x1=18,y0=0.50,y1=0.68;"),
        ("[0.15,0.20,0.25,0.30,0.35].forEach(v=>{", "[5,8,11,14,17].forEach(v=>{"),
        ("'middle'},v.toFixed(2))});\n[0.50", "'middle'},v+'x')});\n[0.50"),
        ("'Tokenization equity: Gini of per-language token counts (lower is more even)'",
         "'Tokenization equity: max/min ratio of per-language token counts (lower is more even)'"),
        ("D.reduce((s,d)=>s+d.token_gini,0)/n", "D.reduce((s,d)=>s+d.token_max_min,0)/n"),
        ("(d.token_gini-mx)*(d.one_minus_auc-my)", "(d.token_max_min-mx)*(d.one_minus_auc-my)"),
        ("(d.token_gini-mx)**2", "(d.token_max_min-mx)**2"),
        ("x1:X(0.16),x2:X(0.35),y1:Y(a+b*0.16),y2:Y(a+b*0.35)", "x1:X(5.4),x2:X(16.6),y1:Y(a+b*5.4),y2:Y(a+b*16.6)"),
        ("const cx=X(d.token_gini)", "const cx=X(d.token_max_min)"),
        ("token Gini ${d.token_gini.toFixed(3)} (max/min ${d.token_max_min.toFixed(1)})",
         "max/min tokens ${d.token_max_min.toFixed(1)}x (Gini ${d.token_gini.toFixed(3)})"),
        ("<th>Token Gini</th><th>Max/min tokens</th>", "<th>Max/min tokens</th><th>Token Gini</th>"),
        ("<td>${d.token_gini.toFixed(3)}</td><td>${d.token_max_min.toFixed(1)}</td>", "<td>${d.token_max_min.toFixed(1)}x</td><td>${d.token_gini.toFixed(3)}</td>"),
        ("Token Gini is the repo's Gini of per-language FLORES token counts, computed over the same 202 languages as the performance metric",
         "Max/min is the largest per-language FLORES token count divided by the smallest, as in the token-cost-equity repo, computed over the same 202 languages as the performance metric. It depends only on the two extreme languages: the maximum is usually Santali (Ol Chiki), Shan or Tamasheq, and the minimum is usually Chinese or Cantonese"),
    ]
    for a, b in R:
        assert a in tpl, a[:70]
        tpl = tpl.replace(a, b)

if yvar in ("chrf_ratio", "err_ratio"):
    # y = best/worst language ratio of mean chrF++ (log axis). Pass-rate max/min is undefined: every model has a 0% language.
    Y = [
        ("<title>Max/min token ratio vs performance equity</title>", "<title>Max/min token ratio vs max/min chrF++ ratio</title>"),
        ("<h1>Max/min token ratio vs performance equity</h1>", "<h1>Max/min token ratio vs max/min performance ratio</h1>"),
        ("down = pass rates are more even (lower 1-AUC2, where a sentence passes if chrF++ is above 50). Best is bottom left.",
         "down = the best language is closer to the worst one in translation quality (lower max/min ratio of mean chrF++). Best is bottom left."),
        ("y0=0.50,y1=0.68;", "y0=3,y1=300;"),
        ("'glm-5.3':[0,-12,'middle']", "'glm-5.3':[12,4,'start']"),
        ("'grok-4.7':[10,16,'start']", "'grok-4.7':[-10,-8,'end']"),
        ("Y=v=>m.t+(1-(v-y0)/(y1-y0))*ih;", "Y=v=>m.t+(1-(Math.log10(v)-Math.log10(y0))/(Math.log10(y1)-Math.log10(y0)))*ih;"),
        ("[0.50,0.54,0.58,0.62,0.66].forEach(", "[3,10,30,100,300].forEach("),
        ("'text-anchor':'end'},v.toFixed(2))});", "'text-anchor':'end'},v+'x')});"),
        ("'Performance equity: 1-AUC2 (lower is more even)'", "'Best / worst language chrF++ (log, lower is more even)'"),
        ("D.reduce((s,d)=>s+d.one_minus_auc,0)/n", "D.reduce((s,d)=>s+Math.log10(d.chrf_ratio),0)/n"),
        ("(d.token_max_min-mx)*(d.one_minus_auc-my)", "(d.token_max_min-mx)*(Math.log10(d.chrf_ratio)-my)"),
        ("y1:Y(a+b*5.4),y2:Y(a+b*16.6)", "y1:Y(10**(a+b*5.4)),y2:Y(10**(a+b*16.6))"),
        ("cy=Y(d.one_minus_auc)", "cy=Y(d.chrf_ratio)"),
        ("<br>1-AUC2 ${d.one_minus_auc.toFixed(3)}, average pass@1", "<br>chrF++ best/worst ${d.chrf_ratio.toFixed(1)}x, 1-AUC2 ${d.one_minus_auc.toFixed(3)}, average pass@1"),
        ("<th>1-AUC2</th>", "<th>chrF++ best/worst</th><th>1-AUC2</th>"),
        ("<td>${d.one_minus_auc.toFixed(3)}</td>", "<td>${d.chrf_ratio.toFixed(1)}x</td><td>${d.one_minus_auc.toFixed(3)}</td>"),
        ("a.one_minus_auc-b.one_minus_auc", "a.chrf_ratio-b.chrf_ratio"),
        ("1-AUC2 is the best language's pass rate minus the average pass rate.", "The y axis is the best language's mean chrF++ divided by the worst language's, per model. It replaces a pass-rate max/min because every model has at least one language with a 0% pass rate, which makes that ratio infinite; mean chrF++ never reaches 0. The ratio depends only on the two extreme languages, and the line is fitted in log space."),
    ]
    for a, b in Y:
        assert a in tpl, a[:70]
        tpl = tpl.replace(a, b)

if yvar == "err_ratio":
    # replace the log-scale chrF++ ratio with the linear ratio of the error 1 - chrF++
    E = [
        ("<title>Max/min token ratio vs max/min chrF++ ratio</title>", "<title>Max/min token ratio vs max/min of 1 - chrF++</title>"),
        ("<h1>Max/min token ratio vs max/min performance ratio</h1>", "<h1>Max/min token ratio vs max/min of the error (1 - chrF++)</h1>"),
        ("down = the best language is closer to the worst one in translation quality (lower max/min ratio of mean chrF++). Best is bottom left.",
         "down = the worst language's error (1 - chrF++) is closer to the best language's (lower max/min ratio). Best is bottom left."),
        ("y0=3,y1=300;", "y0=2.2,y1=4.0;"),
        ("'grok-4.7':[-10,-8,'end']", "'grok-4.7':[10,-8,'start']"),
        ("Y=v=>m.t+(1-(Math.log10(v)-Math.log10(y0))/(Math.log10(y1)-Math.log10(y0)))*ih;", "Y=v=>m.t+(1-(v-y0)/(y1-y0))*ih;"),
        ("[3,10,30,100,300].forEach(", "[2.5,3,3.5,4].forEach("),
        ("'text-anchor':'end'},v+'x')});", "'text-anchor':'end'},v.toFixed(1)+'x')});"),
        ("'Best / worst language chrF++ (log, lower is more even)'", "'Max/min of (1 - chrF++) across languages (lower is more even)'"),
        ("D.reduce((s,d)=>s+Math.log10(d.chrf_ratio),0)/n", "D.reduce((s,d)=>s+d.chrf_ratio,0)/n"),
        ("(d.token_max_min-mx)*(Math.log10(d.chrf_ratio)-my)", "(d.token_max_min-mx)*(d.chrf_ratio-my)"),
        ("y1:Y(10**(a+b*5.4)),y2:Y(10**(a+b*16.6))", "y1:Y(a+b*5.4),y2:Y(a+b*16.6)"),
        ("chrF++ best/worst ${d.chrf_ratio.toFixed(1)}x", "max/min of (1 - chrF++) ${d.chrf_ratio.toFixed(2)}x"),
        ("<th>chrF++ best/worst</th>", "<th>Max/min of (1 - chrF++)</th>"),
        ("<td>${d.chrf_ratio.toFixed(1)}x</td>", "<td>${d.chrf_ratio.toFixed(2)}x</td>"),
        ("The y axis is the best language's mean chrF++ divided by the worst language's, per model. It replaces a pass-rate max/min because every model has at least one language with a 0% pass rate, which makes that ratio infinite; mean chrF++ never reaches 0. The ratio depends only on the two extreme languages, and the line is fitted in log space.",
         "The y axis is the largest per-language error divided by the smallest, where error is 1 - chrF++/100, so it equals (1 - worst chrF++) / (1 - best chrF++). The ratio is bounded: a model whose best language scores 75 chrF++ and whose worst scores near 0 gives about 4x. That also means it mostly reflects the best language's score, since a higher ceiling raises the ratio. It depends only on the two extreme languages."),
    ]
    for a, b in E:
        assert a in tpl, a[:70]
        tpl = tpl.replace(a, b)

open(dst, "w").write(tpl.replace("__DATA__", json.dumps(rows)).replace("__DIR__", direction))
print("wrote", dst)
