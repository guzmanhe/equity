#!/usr/bin/env python3
"""Cumulative pass% as Bouquet languages are added, for x->eng and eng->x.

Language order: the Bouquet languages whose code matches the token-cost-equity list (cc_spk_rank) come first in
that rank order; every Bouquet language with no match is appended after them, alphabetically by code.
Matching is exact on the FLORES-style code (eng_Latn, fra_Latn, ...), so near-misses such as cmn_Hans,
ben_Latn or por_Latn_braz1246 count as unmatched.

Per (model, language) there is one sentence, so pass is 0 or 100: pass = chrF++ > THRESH (default 50).
The curve at N is the mean pass over the first N languages. English is not a data point in either direction.

usage: bouquet_cumulative.py bouquet_dir langinfo.csv out_dir [--thresh 50]
"""
import glob
import json
import os
import sys
from pathlib import Path

import pandas as pd

bdir, info_path, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
thresh = float(sys.argv[sys.argv.index("--thresh") + 1]) if "--thresh" in sys.argv else 50.0
out.mkdir(parents=True, exist_ok=True)

LAB = {"claude": "anthropic", "gemini": "google", "gpt": "openai", "muse": "meta"}
d = pd.concat([pd.read_csv(f).assign(model=os.path.basename(os.path.dirname(f)).replace("__default", ""))
               for f in sorted(glob.glob(f"{bdir}/*/scores.csv"))], ignore_index=True)
d["key"] = d.model.map(lambda m: f"{LAB[m.split('-')[0]]}/{m}")
d["pass"] = (d.chrfpp > thresh) * 100.0

info = (pd.read_csv(info_path).drop_duplicates("iso_script")
          .set_index("iso_script")[["name", "cc_spk_rank"]])

tpl_path = Path(__file__).with_name("pass_vs_languages_template.html")
tpl0 = tpl_path.read_text()

order_rows = []
for tag, label, mask, col in (("xeng", "Into English (x→eng)", d.tgt_lang == "eng_Latn", "src_lang"),
                              ("engx", "Out of English (eng→x)", d.src_lang == "eng_Latn", "tgt_lang")):
    s = d[mask].rename(columns={col: "lang"})
    langs = sorted(set(s.lang))
    matched = sorted([l for l in langs if l in info.index], key=lambda l: info.loc[l, "cc_spk_rank"])
    unmatched = sorted(l for l in langs if l not in info.index)
    order = matched + unmatched
    M = len(matched)
    print(f"\n{label}: {len(order)} languages = {M} matched (ranked) + {len(unmatched)} unmatched (alphabetical)")
    wide = s.pivot(index="lang", columns="key", values="pass").loc[order]
    curve = wide.expanding().mean()
    curve.index = range(1, len(order) + 1)
    curve.index.name = "N"
    curve.insert(0, "language_added", order)
    curve.round(3).to_csv(out / f"bouquet_cumulative_{tag}.csv")
    for n in (10, 50, M, len(order)):
        row = curve.drop(columns="language_added").loc[n]
        print(f"  N={n:3d}: min {row.min():5.1f}  max {row.max():5.1f}  mean {row.mean():5.1f}")
    final = curve.drop(columns="language_added").iloc[-1].sort_values(ascending=False)
    print("  final:", ", ".join(f"{k.split('/')[1]} {v:.1f}" for k, v in final.items()))
    tail = wide.iloc[M:].mean().mean()
    head = wide.iloc[:M].mean().mean()
    print(f"  mean pass over the ranked languages {head:.1f} vs over the unmatched ones {tail:.1f}")
    for i, l in enumerate(order, 1):
        order_rows.append(dict(direction=tag, N=i, lang=l, matched=l in info.index,
                               name=info.loc[l, "name"] if l in info.index else "",
                               cc_spk_rank=info.loc[l, "cc_spk_rank"] if l in info.index else ""))

    data = {k: [round(float(v), 2) for v in curve[k]] for k in curve.columns if k != "language_added"}
    names = [[i, l, (info.loc[l, "name"] if l in info.index else l + " (unranked)")] for i, l in enumerate(order, 1)]
    R = [
        ("<title>Average pass% as languages are added</title>", f"<title>Bouquet: average pass% as languages are added, {tag}</title>"),
        ("<h1>Average pass% as languages are added</h1>", f"<h1>Bouquet: average pass% as languages are added ({label})</h1>"),
        ("FLORES-200, direction __DIR__. Languages are added from most to least resourced (Common Crawl pages, then speakers). For each N, the line is the mean pass@1 over the first N languages, where a sentence passes if its chrF++ is above __THRESH__.",
         f"Bouquet micro, {label}: {len(order)} languages, one sentence each, so each language either passes or not (chrF++ above __THRESH__). The first {M} languages are those that match the token-cost-equity list, most resourced first; the remaining {len(unmatched)} have no match and follow in alphabetical order (dashed line). For each N, the line is the share of the first N languages that pass."),
        ("[1,25,50,75,100,125,150,175,K].forEach", "[1,50,100,150,200,250,K].forEach"),
        ("'Number of languages in set (most resourced first)'", "'Number of languages in set (ranked first, then unranked A to Z)'"),
        ("e('line',{x1:m.l,x2:m.l+iw,y1:m.t+ih,y2:m.t+ih,stroke:'var(--axis)'});",
         f"e('line',{{x1:m.l,x2:m.l+iw,y1:m.t+ih,y2:m.t+ih,stroke:'var(--axis)'}});e('line',{{x1:X({M}),x2:X({M}),y1:m.t,y2:m.t+ih,stroke:'var(--mute)','stroke-dasharray':'4 4'}});e('text',{{x:X({M})+6,y:m.t+12}},'unranked languages, A to Z →');"),
        ("lg.insertAdjacentHTML('beforeend','<span><i style=\"border-color:var(--other)\"></i>Other labs</span>');", ""),
        (",'qwen':['var(--s5)','Qwen']", ""),
        ("Language order is the <code>cc_spk_rank</code> list from the clear-coalition-ai token-cost-equity repository. English is not a target in this run and ajp_Arab has no rank in that list, so both are left out: N runs to 202. Each language counts equally.",
         "Ranked languages follow the <code>cc_spk_rank</code> list from the clear-coalition-ai token-cost-equity repository; matching is exact on the language code, so near-misses (for example cmn_Hans, ben_Latn, por_Latn_braz1246) count as unranked. Bouquet has one sentence per language and model, so single steps are noisy and the unranked tail is a different mix of languages from the ranked part, not necessarily lower resourced. Each language counts equally."),
        ("Hover the chart to read every model at a given N and see which language was added. Gray lines are the other labs.",
         "Hover the chart to read every model at a given N and see which language was added. Models from one lab share a colour."),
    ]
    tpl = tpl0
    for a, b in R:
        assert a in tpl, a[:80]
        tpl = tpl.replace(a, b)
    html = tpl.replace("__DATA__", json.dumps(data)).replace("__LANGS__", json.dumps(names)).replace("__THRESH__", str(int(thresh))).replace("__DIR__", tag)
    (out / f"bouquet_cumulative_{tag}.html").write_text(html)

pd.DataFrame(order_rows).to_csv(out / "bouquet_language_order.csv", index=False)
print("\nwrote", out)
