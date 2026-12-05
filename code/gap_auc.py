#!/usr/bin/env python3
"""Per-model "1 - AUC" for a translation direction (default: x-en).

Definition used
---------------
For one model, let s(l) be its score (chrF++ by default, 0-100) on language l.
  best      = max over languages of s(l)             (the model's own best language)
  delta(l)  = best - s(l)                            (gap to the model's best, >= 0)
  1 - AUC   = mean over languages of delta(l) / scale

Dividing by `scale` (100 for chrF++) puts the result in [0, 1]: 0 means the model
is equally good on every language, larger means more uneven. Geometrically it is
the normalised area between the model's best-language line and its per-language
curve. The per-language deltas are written out too, for inspection.

Input
-----
A CSV or parquet with one row per (model, language) and columns
  model_id, lang, <metric>            (metric default: chrfpp)
and optionally a `direction` column (values such as "x-en" / "en-x").
If there is no direction column the file is assumed to hold a single direction,
and you must say which one with --assume-direction; this stops an en-x file
being reported as x-en by accident.

Examples
--------
  python3 gap_auc.py scores/mt_by_direction.csv --assume-direction en-x --direction en-x
  python3 gap_auc.py x2en_by_language.csv --direction x-en --out x_en_gap.csv
"""
import argparse
import sys

import pandas as pd


def norm_dir(s):
    s = str(s).strip().lower().replace("->", "-").replace("_", "-").replace(">", "-")
    s = s.replace("2", "-") if s in ("x2en", "en2x") else s
    return s


def load(path):
    return pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)


def compute(df, metric, scale, min_langs):
    df = df.dropna(subset=[metric]).copy()
    g = df.groupby("model_id")[metric]
    df["best"] = g.transform("max")
    df["delta"] = df["best"] - df[metric]
    best_lang = df.loc[g.idxmax(), ["model_id", "lang"]].set_index("model_id")["lang"]
    summ = df.groupby("model_id").agg(
        n_langs=("lang", "nunique"),
        best_score=("best", "first"),
        mean_score=(metric, "mean"),
        mean_delta=("delta", "mean"),
        max_delta=("delta", "max"),
    )
    summ["best_lang"] = best_lang
    summ["one_minus_auc"] = summ["mean_delta"] / scale
    summ = summ[summ["n_langs"] >= min_langs].sort_values("one_minus_auc")
    return summ.reset_index(), df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("--direction", default="x-en", help="direction to score (default x-en)")
    ap.add_argument("--assume-direction", help="direction of the file if it has no direction column")
    ap.add_argument("--metric", default="chrfpp", help="score column (default chrfpp)")
    ap.add_argument("--scale", type=float, default=100.0, help="metric maximum, for normalising (default 100)")
    ap.add_argument("--min-langs", type=int, default=50, help="drop models scored on fewer languages (default 50)")
    ap.add_argument("--out", default="gap_auc_by_model.csv", help="per-model summary CSV")
    ap.add_argument("--out-lang", default="gap_by_language.csv", help="per-model-per-language delta CSV")
    a = ap.parse_args()

    df = load(a.input)
    want = norm_dir(a.direction)
    if "direction" in df.columns:
        df = df[df["direction"].map(norm_dir) == want]
        if df.empty:
            sys.exit(f"no rows for direction {a.direction!r}")
    elif a.assume_direction is None:
        sys.exit("input has no 'direction' column; pass --assume-direction to say what it holds")
    elif norm_dir(a.assume_direction) != want:
        sys.exit(f"file holds {a.assume_direction!r} but {a.direction!r} was requested; "
                 "x-en results are not in this file")
    for c in ("model_id", "lang", a.metric):
        if c not in df.columns:
            sys.exit(f"missing column {c!r}; have {list(df.columns)}")

    summ, per_lang = compute(df, a.metric, a.scale, a.min_langs)
    summ.to_csv(a.out, index=False)
    per_lang[["model_id", "lang", a.metric, "best", "delta"]].to_csv(a.out_lang, index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(f"direction={a.direction} metric={a.metric} (lower 1-AUC = more even across languages)\n")
        print(summ.to_string(index=False))
    print(f"\nwrote {a.out} and {a.out_lang}")


if __name__ == "__main__":
    main()
