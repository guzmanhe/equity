"""Performance equity by model, laid out like the tokenizer table of the report (top-20 languages next to all FLORES-200
languages): average pass@1 and pass-rate gap (French minus the mean) on the 20 most resourced languages and on all 202, the number of languages
with no passing sentence, and the Global-MMLU Lite gap to English
(mean shortfall below English accuracy over all 23 languages, clipped at 0, in points: the same definition as the FLORES gap,
anchored on English).

English to X only. Sorted by average pass@1 over all languages, not by the gap: the gap measures unevenness, not
quality, so a weak model can look even."""
from pathlib import Path

import pandas as pd

from equitylib import compute as C
from equitylib import io
from analyses import _common as K

TOP = 20


def run(df: pd.DataFrame, out: Path) -> dict:
    p = K.flores(df, K.PASS_METRIC, "en-x")          # rows in resource order
    top = p.iloc[:TOP]
    t = pd.DataFrame({
        f"avg_pass_top{TOP}_pct": top.mean() * 100,
        "avg_pass_all_pct": p.mean() * 100,
        f"pass_gap_top{TOP}": p.loc[K.ANCHOR] - top.mean(),      # French is the reference whether or not it is in the top 20
        "pass_gap_all": C.mean_gap(p, anchor=K.ANCHOR),
        "n_langs_zero_pass": (p == 0).sum(),
        "n_langs": p.notna().sum(),
    })
    g = io.wide(df, "gmmlu", "accuracy")
    if K.GMMLU_ANCHOR in g.index:
        t["gmmlu_gap_to_english_pts"] = C.mean_gap(g, anchor=K.GMMLU_ANCHOR).reindex(t.index) * 100
    t = t.sort_values("avg_pass_all_pct", ascending=False)
    t.index.name = "model"
    K.save_table(t, out, "performance_equity_by_model")
    med = t.median(numeric_only=True)
    return {"median_avg_pass_top": round(float(med[f"avg_pass_top{TOP}_pct"]), 1), "median_avg_pass_all": round(float(med["avg_pass_all_pct"]), 1),
            "median_gap_top": round(float(med[f"pass_gap_top{TOP}"]), 3), "median_gap_all": round(float(med["pass_gap_all"]), 3),
            "tables": ["performance_equity_by_model"]}


if __name__ == "__main__":
    K.main(run)
