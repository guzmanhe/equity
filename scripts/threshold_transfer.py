"""Transfer a corpus-level chrF++ threshold to sentence level.

For every (model, language) the fgeval store has the corpus-level chrF++ over the ~100 FLORES sentences
(``mt_by_direction.csv``) and a chrF++ for each sentence (``output_features.parquet``, ``sent_chrfpp``, first sample).
We ask which sentence-level quantity corresponds to ``corpus chrF++ >= CORPUS_THRESHOLD``:

  * mean sentence chrF++ at the threshold (OLS of mean sentence on corpus), the "correction" of the score itself;
  * the sentence threshold tau that makes "median sentence > tau" (equivalently "share of sentences > tau is at least 50%")
    agree best with the corpus label (balanced accuracy);
  * the share of sentences above the corpus threshold itself, for languages whose corpus score is near it.

Intervals are 95% bootstrap intervals over languages. In X to English the two models that reproduce the English references
are left out. Needs data/raw/hf from ``scripts/download_data.py``. Writes results/tables/threshold_transfer.csv.

    python scripts/threshold_transfer.py [--threshold 54]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HF = ROOT / "data" / "raw" / "hf"
FLAGGED = {"anthropic/claude-fable-5.2", "anthropic/claude-opus-5.5"}


def load(direction: str) -> pd.DataFrame:
    pq, mt = (("output_features.parquet", "mt_by_direction.csv") if direction == "en-x"
              else ("x2en_output_features.parquet", "x2en_mt_by_direction.csv"))
    f = pd.read_parquet(HF / pq, columns=["model_id", "task", "lang", "repeat_idx", "status", "sent_chrfpp"])
    f = f[(f.task == "flores") & (f.repeat_idx == 0) & (f.status == "done")].dropna(subset=["sent_chrfpp"])
    g = f.groupby(["model_id", "lang"]).sent_chrfpp
    s = g.agg(mean="mean", median="median", count="count").reset_index()
    corpus = pd.read_csv(HF / mt)[["model_id", "lang", "n", "chrfpp"]]
    j = s.merge(corpus, on=["model_id", "lang"])
    j = j[(j["count"] >= 50) & (j.n >= 50)]
    return j[~j.model_id.isin(FLAGGED)] if direction == "x-en" else j


def best_cut(score: np.ndarray, label: np.ndarray) -> float:
    cuts = np.arange(30, 80, 0.25)
    ba = [0.5 * (((score > t) & label).sum() / label.sum() + ((score <= t) & ~label).sum() / (~label).sum()) for t in cuts]
    return float(cuts[int(np.argmax(ba))])


def estimate(j: pd.DataFrame, c: float, p_above: pd.Series) -> dict:
    x, lab = j.chrfpp.to_numpy(), (j.chrfpp >= c).to_numpy()
    b, a = np.polyfit(x, j["mean"], 1)
    near = (x >= c - 2) & (x <= c + 2)
    return {"mean_sentence_at_threshold": a + b * c,
            "factor_on_threshold": (a + b * c) / c,
            "offset_corpus_minus_mean_sentence": float(np.median(x - j["mean"])),
            "best_sentence_threshold_for_median": best_cut(j["median"].to_numpy(), lab),
            "share_sentences_above_threshold_near_it": float(p_above[near].mean())}


def run(c: float) -> pd.DataFrame:
    rng, rows = np.random.default_rng(0), []
    for d in ("en-x", "x-en"):
        j = load(d)
        f = pd.read_parquet(HF / ("output_features.parquet" if d == "en-x" else "x2en_output_features.parquet"),
                            columns=["model_id", "task", "lang", "repeat_idx", "status", "sent_chrfpp"])
        f = f[(f.task == "flores") & (f.repeat_idx == 0) & (f.status == "done")].dropna(subset=["sent_chrfpp"])
        j["p"] = f.groupby(["model_id", "lang"]).sent_chrfpp.apply(lambda s: (s > c).mean()).reindex(pd.MultiIndex.from_frame(j[["model_id", "lang"]])).to_numpy()
        est = estimate(j, c, j.p)
        langs = j.lang.unique()
        boots = pd.DataFrame([estimate(j2 := j.set_index("lang").loc[rng.choice(langs, len(langs))].reset_index(), c, j2.p) for _ in range(200)])
        for k, v in est.items():
            rows.append(dict(direction=d, quantity=k, estimate=v, ci_lo=boots[k].quantile(.025), ci_hi=boots[k].quantile(.975), pairs=len(j)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=54.0)
    a = ap.parse_args()
    if not HF.exists():
        sys.exit(f"{HF} not found: run scripts/download_data.py first")
    out = run(a.threshold)
    p = ROOT / "results" / "tables" / "threshold_transfer.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    out.round(4).to_csv(p, index=False)
    print(out.round(3).to_string(index=False))
    print("->", p)
