"""Helpers shared by the analysis modules."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from equitylib import compute as C
from equitylib import io
from equitylib.config import project_root

DEFAULT_DATA = str(project_root() / "data" / "equity_dataset.csv.gz")


DIRECTIONS = ("en-x", "x-en")
DIRECTION_LABEL = {"en-x": "English to X", "x-en": "X to English"}
ANCHOR = "fra_Latn"             # reference language for every gap: French, the best language of every model in English to X,
                                # fixed so that gaps are comparable across models, directions and language subsets
GMMLU_ANCHOR = "en"             # Global-MMLU reference: English, the language the questions were written in
PASS_THRESHOLD = 54              # a sentence passes if its sentence-level chrF++ is above this (0-100 scale)
PASS_METRIC = f"pass_rate_{PASS_THRESHOLD}"      # the dataset metric holding the share of passing sentences
MEMORISED_THRESHOLD = 0.05      # share of outputs identical to the English reference above which a model is flagged


def suffix(direction: str) -> str:
    """File-name suffix: none for English to X (the original outputs), ``_xen`` for X to English."""
    return "" if direction == "en-x" else "_xen"


def tag(direction: str) -> str:
    return {"en-x": "enx", "x-en": "xen"}[direction]


def eval_languages(df: pd.DataFrame, direction: str = "en-x") -> list[str]:
    """The evaluated FLORES languages that have a resource rank, most resourced first. English is neither a target
    (English to X) nor a source (X to English). ``ajp_Arab`` is left out, as in token-cost-equity: its ISO 639-3 code
    was deprecated and merged into ``apc`` (``apc_Arab`` is evaluated)."""
    info = io.languages(df)
    present = io.wide(df, "flores", "chrfpp", direction).index
    return [l for l in info.index if l in present and l != "eng_Latn"]


def flores(df: pd.DataFrame, metric: str, direction: str = "en-x", min_langs: int = 50) -> pd.DataFrame:
    """FLORES wide frame (rows = evaluated languages in resource order, columns = fully scored models)."""
    w = io.wide(df, "flores", metric, direction).loc[eval_languages(df, direction)]
    return io.full_models(w, min_langs)


def flagged(df: pd.DataFrame, direction: str) -> set[str]:
    """Models whose output equals the English FLORES reference for more than 5% of sentences in ``direction``.
    Only X to English can show this (the reference is English); such scores reflect recall, not translation."""
    if direction != "x-en":
        return set()
    r = io.select(df, "reference_match", "exact_match_rate", direction)
    r = r[r["label"] == "all"].set_index("model")["value"]
    return set(r[r > MEMORISED_THRESHOLD].index)


def save_table(t: pd.DataFrame, out: Path, name: str, index: bool = True) -> Path:
    p = Path(out) / "tables" / f"{name}.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    t.round(5).to_csv(p, index=index)
    return p


def fig_path(out: Path, name: str) -> Path:
    return Path(out) / "figures" / f"{name}.png"


def main(run) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--out", default=str(project_root() / "results"))
    a = ap.parse_args()
    res = run(io.load(a.data), Path(a.out))
    for k, v in res.items():
        print(f"{k}: {v}")


def frontier(t: pd.DataFrame, x: str, y: str, excluded: set[str] | None = None, **kw):
    """Pareto frontier as a boolean array aligned with ``t``; models in ``excluded`` (those that reproduce the English
    references) neither sit on the frontier nor push others off it."""
    import numpy as np
    from equitylib import compute as C
    keep = ~t.index.isin(excluded or set())
    out = np.zeros(len(t), bool)
    out[keep] = C.pareto_frontier(t[keep], x, y, **kw).to_numpy()
    return out


def rho_excl(t: pd.DataFrame, x: str, y: str, excluded: set[str] | None = None) -> float:
    """Spearman correlation across models, leaving out ``excluded`` models (those that reproduce the English references)."""
    k = t[~t.index.isin(excluded or set())] if t.index.name == "model" else t
    return C.spearman(k[x], k[y])
