"""Equity measurements, all on pandas. No I/O and no plotting in this module.

Conventions
-----------
* ``wide`` is a DataFrame with one row per language and one column per model (or tokenizer); values are a
  quality score (chrF++, pass rate, accuracy) or a cost (token counts).
* ``order`` is a list of language codes, the sequence in which languages are "added" for cumulative curves.
* Quality scores are "higher is better"; every equity measure returned here is "lower is more even".

Measures
--------
``mean_gap``            gap: mean over languages of (the model's best language minus the language) / scale.
``cumulative_gap``     the same gap measured on the first N languages, for N = 1..K (pass-rate gap when applied to pass rates).
``gini``               Gini coefficient of non-negative values (same formula as token-cost-equity).
``max_min_ratio``      largest value divided by the smallest (only meaningful for strictly positive values).
``cumulative_stat``    any of the above applied to the first N languages (token-cost-equity style curves).
"""
from __future__ import annotations

from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd

# Macrolanguage members treated as the same language when matching codes to the ranked list.
NEAR_ISO = {"cmn": "zho", "ekk": "est", "gug": "grn", "gax": "gaz", "quz": "quy", "quh": "quy"}


# ---------------------------------------------------------------- scalar statistics
def gini(values: Iterable[float]) -> float:
    """Gini coefficient, ``G = 2 * sum(i * x_i) / (n * sum(x)) - (n + 1) / n`` with x sorted ascending."""
    x = np.sort(np.asarray(list(values), dtype=float))
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return float("nan")
    if (x < 0).any():
        raise ValueError("Gini coefficient requires non-negative values")
    if x.sum() == 0:
        raise ValueError("Gini coefficient is undefined when all values are zero")
    n = len(x)
    return float(2 * np.sum(np.arange(1, n + 1) * x) / (n * x.sum()) - (n + 1) / n)


def max_min_ratio(values: Iterable[float]) -> float:
    """Largest value over smallest value (``inf`` if the smallest is 0)."""
    x = np.asarray(list(values), dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return float("nan")
    lo = x.min()
    return float("inf") if lo == 0 else float(x.max() / lo)


def spearman(a: pd.Series, b: pd.Series) -> float:
    """Spearman rank correlation without scipy (Pearson on ranks)."""
    j = pd.concat([a, b], axis=1).dropna()
    return float(j.iloc[:, 0].rank().corr(j.iloc[:, 1].rank())) if len(j) > 2 else float("nan")


# ---------------------------------------------------------------- gaps to the best language
def gap_by_language(wide: pd.DataFrame) -> pd.DataFrame:
    """delta(l) = best(model) - score(model, l): how far each language is from the model's best language."""
    return wide.rsub(wide.max(), axis=1)


def mean_gap(wide: pd.DataFrame, scale: float = 1.0) -> pd.Series:
    """gap per model: mean over languages of the gap to the model's best language, divided by ``scale``.

    Use ``scale=100`` for chrF++ (0-100) and ``scale=1`` for pass rates and accuracies (already 0-1).
    Equals ``(best - mean) / scale``. 0 means the model is equally good on every language.
    """
    return (wide.max() - wide.mean()) / scale


def best_language(wide: pd.DataFrame) -> pd.Series:
    return wide.idxmax()


# ---------------------------------------------------------------- cumulative curves
def _ordered(wide: pd.DataFrame, order: Sequence[str]) -> pd.DataFrame:
    missing = [l for l in order if l not in wide.index]
    if missing:
        raise KeyError(f"{len(missing)} languages in `order` are not in the data, e.g. {missing[:3]}")
    return wide.loc[list(order)]


def cumulative_mean(wide: pd.DataFrame, order: Sequence[str]) -> pd.DataFrame:
    """Mean score over the first N languages of ``order``, N = 1..K (rows are N)."""
    c = _ordered(wide, order).expanding().mean()
    c.index = pd.RangeIndex(1, len(c) + 1, name="N")
    return c


def cumulative_gap(wide: pd.DataFrame, order: Sequence[str], scale: float = 1.0) -> pd.DataFrame:
    """Gap to the best language measured within the first N languages: expanding max minus expanding mean."""
    w = _ordered(wide, order)
    c = (w.expanding().max() - w.expanding().mean()) / scale
    c.index = pd.RangeIndex(1, len(c) + 1, name="N")
    return c


def cumulative_stat(wide: pd.DataFrame, order: Sequence[str], fn: Callable[[pd.Series], float], start: int = 2) -> pd.DataFrame:
    """Apply ``fn`` (for example :func:`gini` or :func:`max_min_ratio`) to the first N languages for N = start..K."""
    w = _ordered(wide, order)
    rows = {n: w.iloc[:n].apply(fn) for n in range(start, len(w) + 1)}
    out = pd.DataFrame(rows).T
    out.index.name = "N"
    return out


# ---------------------------------------------------------------- language ordering
def language_order(langs: Iterable[str], info: pd.DataFrame, near: bool = False) -> pd.DataFrame:
    """Order languages by the token-cost-equity ``cc_spk_rank`` (1 = most resourced).

    ``info`` is indexed by FLORES code with columns ``cc_spk_rank``, ``iso_639_3`` (and optionally ``name``).
    Matched languages come first in rank order; with ``near=True`` a language also matches when
      (a) a dialect tag is dropped (``por_Latn_braz1246`` -> ``por_Latn``),
      (b) the list has the same ISO 639-3 language in another script (``ben_Latn`` -> ``ben_Beng``),
      (c) it is a member of a macrolanguage the list covers through another member (``NEAR_ISO``).
    A near match takes the rank of the language it maps to; ties go exact first, then by code.
    Unmatched languages are appended alphabetically. Returns a frame with
    ``N, lang, match_type, matched_to, cc_spk_rank`` (``match_type`` is exact / near / none).
    """
    rows = []
    for code in sorted(set(langs)):
        target, kind = _resolve(code, info, near)
        rank = info.loc[target, "cc_spk_rank"] if target is not None else np.nan
        rows.append(dict(lang=code, match_type=kind, matched_to=target, cc_spk_rank=rank))
    df = pd.DataFrame(rows)
    df["_u"] = df.match_type == "none"
    df["_e"] = df.match_type != "exact"
    df = df.sort_values(["_u", "cc_spk_rank", "_e", "lang"]).drop(columns=["_u", "_e"]).reset_index(drop=True)
    df.insert(0, "N", df.index + 1)
    return df


def _resolve(code: str, info: pd.DataFrame, near: bool):
    if code in info.index:
        return code, "exact"
    if not near:
        return None, "none"
    parts = code.split("_")
    base = "_".join(parts[:2])
    if base != code and base in info.index:
        return base, "near"
    iso, script = parts[0], parts[1] if len(parts) > 1 else ""
    cand = info[info["iso_639_3"] == NEAR_ISO.get(iso, iso)]
    if len(cand):
        same = [c for c in cand.index if c.split("_")[-1] == script]
        return (same[0] if same else cand["cc_spk_rank"].idxmin()), "near"
    return None, "none"


# ---------------------------------------------------------------- model-level helpers
def pareto_frontier(df: pd.DataFrame, x: str, y: str, x_better: str = "low", y_better: str = "low") -> pd.Series:
    """Boolean Series: True where no other row is at least as good on both axes and strictly better on one."""
    sx = 1 if x_better == "low" else -1
    sy = 1 if y_better == "low" else -1
    X, Y = sx * df[x].to_numpy(), sy * df[y].to_numpy()
    keep = []
    for i in range(len(df)):
        dom = (X <= X[i]) & (Y <= Y[i]) & ((X < X[i]) | (Y < Y[i]))
        keep.append(not dom.any())
    return pd.Series(keep, index=df.index, name="on_frontier")


def distribution_summary(wide: pd.DataFrame) -> pd.DataFrame:
    """Per model: mean, quartiles, min, max and number of languages at exactly 0 (a pass rate or accuracy of 0)."""
    q = wide.quantile([0.25, 0.5, 0.75]).T
    q.columns = ["q25", "median", "q75"]
    return pd.concat([wide.mean().rename("mean"), q, wide.min().rename("min"), wide.max().rename("max"),
                      (wide == 0).sum().rename("n_zero")], axis=1)


def share_below(wide: pd.DataFrame, threshold: float) -> pd.Series:
    """Share of languages whose score is below ``threshold``."""
    return (wide < threshold).mean()
