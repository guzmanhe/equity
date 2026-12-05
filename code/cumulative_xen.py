#!/usr/bin/env python3
"""Cumulative mean chrF++ as languages are added (token-cost-equity cc_spk_rank order), x->en vs en->x.

Input is sotm-2026-12/results/figures/direction_languages.csv: per language, the mean over the 12 models
present in both runs that do not reproduce the English references (claude-fable-5.2 and claude-opus-5.5
left out). It has NO per-model values, so this is one pooled curve per direction, not one per model.

usage: cumulative_xen.py direction_languages.csv langinfo.csv out_dir
"""
import json
import sys
from pathlib import Path

import pandas as pd

dl_path, info_path, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
dl = pd.read_csv(dl_path)
info = (pd.read_csv(info_path).drop_duplicates("iso_script")
          [["iso_script", "name", "cc_spk_rank"]].rename(columns={"iso_script": "lang", "name": "lname"}))
d = dl.merge(info, on="lang", how="inner").sort_values("cc_spk_rank").reset_index(drop=True)
print(f"{len(dl)} languages in file, {len(d)} with a rank; dropped: {sorted(set(dl.lang) - set(d.lang))}")
d["N"] = d.index + 1
curve = pd.DataFrame({"x_en": d.x_en.expanding().mean(), "en_x": d.en_x.expanding().mean()})
curve["gap"] = curve.x_en - curve.en_x
curve.insert(0, "N", d.N)
curve["language_added"] = d.lang
out.mkdir(parents=True, exist_ok=True)
curve.round(3).to_csv(out / "cumulative_xen_vs_enx.csv", index=False)
print(curve.loc[[0, 9, 24, 49, 99, 149, len(d) - 1], ["N", "x_en", "en_x", "gap"]].round(1).to_string(index=False))

data = {"dir/Into English (x→en)": [round(v, 2) for v in curve.x_en],
        "dir/Out of English (en→x)": [round(v, 2) for v in curve.en_x]}
langs = [[int(r.N), r.lang, r.lname] for r in d.itertuples()]
tpl = Path(__file__).with_name("pass_vs_languages_template.html").read_text()
R = [
    ("<title>Average pass% as languages are added</title>", "<title>Cumulative chrF++ as languages are added, x→en vs en→x</title>"),
    ("<h1>Average pass% as languages are added</h1>", "<h1>Mean chrF++ as languages are added: into vs out of English</h1>"),
    ("FLORES-200, direction __DIR__. Languages are added from most to least resourced (Common Crawl pages, then speakers). For each N, the line is the mean pass@1 over the first N languages, where a sentence passes if its chrF++ is above __THRESH__.",
     "FLORES-200. Languages are added from most to least resourced (Common Crawl pages, then speakers). For each N, the line is the mean chrF++ over the first N languages, pooled over the 12 models that do not reproduce the English references."),
    ("const FAM={'anthropic':['var(--s1)','Anthropic'],'google':['var(--s2)','Google'],'meta':['var(--s3)','Meta'],'openai':['var(--s4)','OpenAI'],'qwen':['var(--s5)','Qwen']};",
     "const FAM={'dir':['var(--s2)','']};const COL={'Into English (x→en)':'var(--s2)','Out of English (en→x)':'var(--s1)'};"),
    ("const colour=m=>(FAM[fam(m)]||['var(--other)'])[0];", "const colour=m=>COL[lab(m)];"),
    ("Object.values(FAM).forEach(([c,n])=>lg.insertAdjacentHTML('beforeend',`<span><i style=\"border-color:${c}\"></i>${n}</span>`));lg.insertAdjacentHTML('beforeend','<span><i style=\"border-color:var(--other)\"></i>Other labs</span>');",
     "Object.entries(COL).forEach(([n,c])=>lg.insertAdjacentHTML('beforeend',`<span><i style=\"border-color:${c}\"></i>${n}</span>`));"),
    ("e('text',{x:14,y:m.t+ih/2,'text-anchor':'middle',transform:`rotate(-90 14 ${m.t+ih/2})`},'Average pass@1 over the set (%)');",
     "e('text',{x:14,y:m.t+ih/2,'text-anchor':'middle',transform:`rotate(-90 14 ${m.t+ih/2})`},'Mean chrF++ over the set');"),
    ("'text-anchor':'end'},v+'%')}", "'text-anchor':'end'},v)}"),
    ("${o.v.toFixed(1)}%</td>", "${o.v.toFixed(1)}</td>"),
    ("'stroke-width':FAM[fam(k)]?2:1.4,'stroke-opacity':FAM[fam(k)]?1:.8", "'stroke-width':2.5,'stroke-opacity':1"),
    ("'<span><i style=\"border-color:var(--other)\"></i>Other labs</span>'", "''") if False else ("Hover the chart to read every model at a given N and see which language was added. Gray lines are the other labs.",
     "Hover the chart to read both lines at a given N and see which language was added."),
    ("Language order is the <code>cc_spk_rank</code> list from the clear-coalition-ai token-cost-equity repository. English is not a target in this run and ajp_Arab has no rank in that list, so both are left out: N runs to 202. Each language counts equally.",
     "Language order is the <code>cc_spk_rank</code> list from the clear-coalition-ai token-cost-equity repository; ajp_Arab has no rank in that list and is left out. Each language counts equally. Source: direction_languages.csv from the sotm-2026-12 results, which holds only the mean over 12 models per language, so this is one pooled curve per direction, not one per model. claude-fable-5.2 and claude-opus-5.5 are excluded because they reproduce the English references. chrF++ is not fully comparable across scripts."),
    ("1-AUC2 for a set", "1-AUC2 for a set") if False else ("<th>Model</th>", "<th>Direction</th>"),
]
for a, b in R:
    assert a in tpl, a[:80]
    tpl = tpl.replace(a, b)
html = tpl.replace("__DATA__", json.dumps(data)).replace("__LANGS__", json.dumps(langs)).replace("__THRESH__", "50").replace("__DIR__", "")
(out / "cumulative_xen_vs_enx.html").write_text(html)
print("wrote", out / "cumulative_xen_vs_enx.html")
