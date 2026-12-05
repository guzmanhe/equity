"""Helpers shared by the analysis modules."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from equitylib import compute as C
from equitylib import io
from equitylib.config import project_root

DEFAULT_DATA = str(project_root() / "data" / "equity_dataset.csv.gz")


def eval_languages(df: pd.DataFrame) -> list[str]:
    """The evaluated FLORES target languages that have a resource rank, most resourced first (English is not a
    target in the en->X run; ajp_Arab has no rank in the token-cost-equity list, so it is left out)."""
    info = io.languages(df)
    present = io.wide(df, "flores", "chrfpp", "en-x").index
    return [l for l in info.index if l in present and l != "eng_Latn"]


def flores(df: pd.DataFrame, metric: str, min_langs: int = 50) -> pd.DataFrame:
    """FLORES en->X wide frame (rows = evaluated languages in resource order, columns = fully scored models)."""
    w = io.wide(df, "flores", metric, "en-x").loc[eval_languages(df)]
    return io.full_models(w, min_langs)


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
