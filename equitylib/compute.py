"""Equity measurements, all on pandas. No I/O and no plotting in this module.

Conventions
-----------
* ``wide`` is a DataFrame with one row per language and one column per model (or tokenizer); values are a
  quality score (chrF++, pass rate, accuracy) or a cost (token counts).
* ``order`` is a list of language codes, the sequence in which languages are "added" for cumulative curves.
* Quality scores are "higher is better"; every equity measure returned here is "lower is more even".

Measures
--------
``mean_gap``            gap: mean over languages of max(reference language minus the language, 0) / scale. The reference is the
                       model's best language by default, or a fixed ``anchor`` language (the analyses use French) so that
                       gaps are comparable across models, directions and language subsets.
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


# ---------------------------------------------------------------- gaps to a reference language
def _reference(wide: pd.DataFrame, anchor: str | None) -> pd.Series:
    """Per-model reference score: the model's best language, or the fixed ``anchor`` language when given."""
    if anchor is None:
        return wide.max()
    if anchor not in wide.index:
        raise KeyError(f"anchor language {anchor!r} is not in the data")
    return wide.loc[anchor]


def gap_by_language(wide: pd.DataFrame, anchor: str | None = None) -> pd.DataFrame:
    """delta(l) = max(reference(model) - score(model, l), 0): how far each language falls below the reference language
    (the model's best language, or ``anchor``). Languages that score above an anchor count as 0, so they do not offset
    the shortfall of others (with the best language as the reference no delta is negative, so nothing changes)."""
    return wide.rsub(_reference(wide, anchor), axis=1).clip(lower=0)


def mean_gap(wide: pd.DataFrame, scale: float = 1.0, anchor: str | None = None) -> pd.Series:
    """gap per model: mean over languages of ``gap_by_language`` (the shortfall below the reference language, clipped at
    0), divided by ``scale``.

    Use ``scale=100`` for chrF++ (0-100) and ``scale=1`` for pass rates and accuracies (already 0-1).
    The reference is the model's best language by default (the gap then equals ``(best - mean) / scale`` and 0 means the
    model is equally good on every language), or the fixed ``anchor`` language, which makes gaps comparable across models.
    """
    return gap_by_language(wide, anchor).mean() / scale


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


def cumulative_gap(wide: pd.DataFrame, order: Sequence[str], scale: float = 1.0, anchor: str | None = None) -> pd.DataFrame:
    """Gap measured within the first N languages: the best language among them (expanding max) minus their mean, or,
    with ``anchor``, the mean of the shortfalls below the anchor language's score (fixed, whether or not it is among the
    first N), each clipped at 0 as in ``gap_by_language``."""
    w = _ordered(wide, order)
    if anchor is None:
        c = (w.expanding().max() - w.expanding().mean()) / scale
    else:
        c = w.rsub(_reference(wide, anchor), axis=1).clip(lower=0).expanding().mean() / scale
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


# ---------------------------------------------------------------- variance decomposition
def two_way_anova(wide: pd.DataFrame) -> pd.DataFrame:
    """Two-way ANOVA of a complete language x model table with one value per cell (additive model).

    score[l, m] = grand mean + language effect + model effect + residual. With one value per cell the residual holds
    the language x model interaction (plus sampling noise), so the F tests of the two main effects are tested against it.
    Returns one row per source (``language``, ``model``, ``residual``, ``total``) with ss, df, ms, F, p, ``eta_sq``
    (share of the total sum of squares), ``partial_eta_sq`` (ss / (ss + residual ss)) and ``omega_sq`` (less biased
    share). Raises if the table has missing cells."""
    from scipy import stats

    x = wide.to_numpy(float)
    if np.isnan(x).any():
        raise ValueError("two_way_anova needs a complete table (no missing cells)")
    n_l, n_m = x.shape
    g = x.mean()
    ss_l = n_m * ((x.mean(axis=1) - g) ** 2).sum()
    ss_m = n_l * ((x.mean(axis=0) - g) ** 2).sum()
    ss_t = ((x - g) ** 2).sum()
    ss_r = ss_t - ss_l - ss_m
    df_l, df_m, df_r = n_l - 1, n_m - 1, (n_l - 1) * (n_m - 1)
    ms_r = ss_r / df_r
    rows = {}
    for name, ss, d in (("language", ss_l, df_l), ("model", ss_m, df_m)):
        f = (ss / d) / ms_r
        rows[name] = {"ss": ss, "df": d, "ms": ss / d, "F": f, "p": float(stats.f.sf(f, d, df_r)),
                      "eta_sq": ss / ss_t, "partial_eta_sq": ss / (ss + ss_r), "omega_sq": (ss - d * ms_r) / (ss_t + ms_r)}
    rows["residual"] = {"ss": ss_r, "df": df_r, "ms": ms_r, "eta_sq": ss_r / ss_t}
    rows["total"] = {"ss": ss_t, "df": n_l * n_m - 1, "eta_sq": 1.0}
    return pd.DataFrame(rows).T[["ss", "df", "ms", "F", "p", "eta_sq", "partial_eta_sq", "omega_sq"]]


def tukey_nonadditivity(wide: pd.DataFrame) -> dict:
    """Tukey's one-degree-of-freedom test for non-additivity on a complete language x model table: whether the
    residual of the additive model has a multiplicative language x model component (models differing more on some
    languages than others in proportion to the main effects). Returns ss, F, p and that component's share of the residual."""
    from scipy import stats

    x = wide.to_numpy(float)
    n_l, n_m = x.shape
    g = x.mean()
    a, b = x.mean(axis=1) - g, x.mean(axis=0) - g
    ss_n = (a @ x @ b) ** 2 / ((a ** 2).sum() * (b ** 2).sum())
    ss_r = ((x - g - a[:, None] - b[None, :]) ** 2).sum()
    df_e = (n_l - 1) * (n_m - 1) - 1
    f = ss_n / ((ss_r - ss_n) / df_e)
    return {"ss": ss_n, "F": f, "df": (1, df_e), "p": float(stats.f.sf(f, 1, df_e)), "share_of_residual": ss_n / ss_r}
