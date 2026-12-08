"""Load the consolidated dataset and slice it into the wide frames that :mod:`equitylib.compute` expects."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .build import DATASET_PATH

# Models left out of every analysis. Command A+ writes its reasoning into the answer in about 38% of FLORES outputs
# (reasoning was disabled in the request and no reasoning tokens are reported), so its scores and costs measure that
# format failure rather than translation. Its tokenizer stays in the tokenizer comparison (``tokens`` rows).
EXCLUDED_MODELS = frozenset({"cohere/command-a-plus"})

_TEXT = ["source", "direction", "model", "lang", "src_lang", "tgt_lang", "metric", "label", "note"]


def load(path: str | Path = DATASET_PATH, exclude: frozenset[str] = EXCLUDED_MODELS) -> pd.DataFrame:
    """Read ``equity_dataset.csv.gz`` (blank text fields become empty strings, not NaN), without the rows of the
    models in ``exclude``."""
    df = pd.read_csv(path, keep_default_na=False, low_memory=False, dtype={c: str for c in _TEXT})
    df = df[~df["model"].isin(exclude)].reset_index(drop=True)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df["n"] = pd.to_numeric(df["n"], errors="coerce")
    return df


def select(df: pd.DataFrame, source: str, metric: str | None = None, direction: str | None = None) -> pd.DataFrame:
    m = df["source"] == source
    if metric is not None:
        m &= df["metric"] == metric
    if direction is not None:
        m &= df["direction"] == direction
    return df[m]


def wide(df: pd.DataFrame, source: str, metric: str, direction: str | None = None,
         index: str = "lang", columns: str = "model") -> pd.DataFrame:
    """Pivot one metric to rows = ``index`` (language) and columns = ``columns`` (model)."""
    s = select(df, source, metric, direction)
    return s.pivot_table(index=index, columns=columns, values="value", aggfunc="first")


def languages(df: pd.DataFrame) -> pd.DataFrame:
    """Language table indexed by FLORES code: name, iso_639_3, cc_spk_rank, joshi_class."""
    r = select(df, "language", "cc_spk_rank").set_index("lang")
    out = pd.DataFrame({"name": r["label"], "iso_639_3": r["note"], "cc_spk_rank": r["value"].astype(int)})
    j = select(df, "language", "joshi_class").set_index("lang")["value"]
    out["joshi_class"] = j.reindex(out.index)
    return out.sort_values("cc_spk_rank")


def gmmlu_language_map(df: pd.DataFrame) -> pd.Series:
    m = select(df, "language_map").set_index("lang")["label"]
    return m


def tokenizer_map(df: pd.DataFrame) -> pd.DataFrame:
    """evaluated model -> tokenizer name and match type (exact / proxy)."""
    t = select(df, "tokenizer_map").set_index("model")
    return t[["label", "note"]].rename(columns={"label": "tokenizer", "note": "match"})


def bouquet_aliases(df: pd.DataFrame) -> pd.Series:
    """Bouquet model name -> fgeval model id, for models present in both benchmarks."""
    a = select(df, "model_alias", "bouquet_model")
    return pd.Series(a["model"].to_numpy(), index=a["label"].to_numpy())


def provenance(df: pd.DataFrame) -> pd.DataFrame:
    """Upstream revisions the dataset was built from."""
    p = select(df, "provenance")
    return p[["model", "label", "note"]].rename(columns={"model": "source", "label": "revision", "note": "repo"}).reset_index(drop=True)


def full_models(w: pd.DataFrame, min_langs: int = 50) -> pd.DataFrame:
    """Drop models scored on fewer than ``min_langs`` languages (mistral-large-4-0 failed its pilot)."""
    return w.loc[:, w.notna().sum() >= min_langs]
