"""Long-format exports in the style of token-cost-equity (``model,N,<metric>``; languages as ``iso_script``).

token-cost-equity writes ``03_output_analysis/gini_flores200.csv`` as ``model,N,gini`` where N is the number of
languages in the set (languages added in ``cc_spk_rank`` order, N from 2). These helpers write our curves and
per-language tables with the same shapes, so they can be concatenated with or compared to its outputs.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def curve_long(curve: pd.DataFrame, value: str, model: str = "model", n: str = "N") -> pd.DataFrame:
    """Wide cumulative curve (rows = N, columns = models) -> long ``model, N, <value>`` sorted by model then N."""
    out = curve.rename_axis(n).reset_index().melt(id_vars=n, var_name=model, value_name=value)
    return out[[model, n, value]].dropna(subset=[value]).sort_values([model, n], kind="stable").reset_index(drop=True)


def per_language_long(wide: pd.DataFrame, value: str, model: str = "model", lang: str = "iso_script") -> pd.DataFrame:
    """Wide frame (rows = languages, columns = models) -> long ``model, iso_script, <value>``."""
    out = wide.rename_axis(lang).reset_index().melt(id_vars=lang, var_name=model, value_name=value)
    return out[[model, lang, value]].dropna(subset=[value]).sort_values([model, lang], kind="stable").reset_index(drop=True)


def order_long(order: pd.DataFrame) -> pd.DataFrame:
    """A :func:`equitylib.compute.language_order` frame with the language column named ``iso_script``."""
    return order.rename(columns={"lang": "iso_script"})


def write_long(df: pd.DataFrame, out: str | Path, name: str, digits: int = 6) -> Path:
    """Write ``results/long/<name>.csv``."""
    p = Path(out) / "long" / f"{name}.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    df.round(digits).to_csv(p, index=False)
    return p
