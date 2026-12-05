"""Into vs out of English from the pooled sotm-2026-12 results: cumulative curves and a class-level 1-AUC.

The x->en run is not published per model and language yet, so this uses (a) the per-language mean over the 12
models that do not reproduce the English references and (b) per-model scores by Joshi class."""
from pathlib import Path

import pandas as pd

from equitylib import compute as C
from equitylib import io, plots as P
from analyses import _common as K

MEMORISED = ["anthropic/claude-fable-5.2", "anthropic/claude-opus-5.5"]   # reproduce the English FLORES references


def run(df: pd.DataFrame, out: Path) -> dict:
    info = io.languages(df)
    pooled = pd.DataFrame({"Into English (x to en)": io.wide(df, "sotm_pooled", "x_en", columns="model").iloc[:, 0],
                           "Out of English (en to x)": io.wide(df, "sotm_pooled", "en_x", columns="model").iloc[:, 0]})
    order = C.language_order(pooled.index, info).query("match_type == 'exact'").lang.tolist()
    cum = C.cumulative_mean(pooled, order)
    K.save_table(cum.assign(language_added=order), out, "direction_cumulative_pooled")
    fig, ax = P.new_axes((10.5, 6.0))
    for col, c in zip(cum.columns, ("#257de0", "#f47230")):
        ax.plot(cum.index, cum[col], color=c, lw=2.4)
        ax.annotate(f"{col} {cum[col].iloc[-1]:.1f}", (cum.index.max(), cum[col].iloc[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=P.INK, annotation_clip=False)
    ax.set_xlabel("Number of languages in the set (most resourced first)")
    ax.set_ylabel("Mean chrF++ over the first N languages")
    ax.set_xlim(1, len(order))
    ax.set_title("Mean chrF++ as languages are added: into vs out of English")
    fig.text(0.01, -0.02, "Pooled over the 12 models that do not reproduce the English references; one curve per direction, not per model.",
             fontsize=8.5, color=P.MUTE)
    p1 = P.save(fig, K.fig_path(out, "direction_cumulative_pooled"))

    cls = io.select(df, "sotm_class").query("direction in ['x-en', 'en-x']")
    rows = {}
    for d in ("x-en", "en-x"):
        w = cls[cls.direction == d].pivot_table(index="label", columns="model", values="value")
        rows[d] = C.gap_auc(w, scale=100)
    t = pd.DataFrame(rows).rename(columns={"x-en": "one_minus_auc_class_x_en", "en-x": "one_minus_auc_class_en_x"}).dropna()
    t["reproduces_references"] = t.index.isin(MEMORISED)
    t = t.sort_values("one_minus_auc_class_x_en")
    t.index.name = "model"
    K.save_table(t, out, "direction_class_level_auc")
    return {"figure": p1.name, "table": "direction_class_level_auc.csv",
            "final_x_en": round(cum.iloc[-1, 0], 1), "final_en_x": round(cum.iloc[-1, 1], 1)}


if __name__ == "__main__":
    K.main(run)
