"""Compatibility with clear-coalition-ai/token-cost-equity: our functions must reproduce its published tables.

Its ``token_count_equity_metrics.py`` computes, for each tokenizer and N = 2..203, the Gini and max/min ratio of the
token counts of the N most resourced languages (``cc_spk_rank <= N``, English is rank 1). The published tables are
``gini_flores200.csv`` (model, N, gini) and ``ratio_flores200.csv`` (model, N, max_min_ratio).
"""
from pathlib import Path

import pandas as pd
import pytest

from equitylib import compute as C
from equitylib import export as X

HERE = Path(__file__).resolve().parent
RAW = HERE.parent / "data" / "raw" / "github"


def _reproduce(tokens: pd.DataFrame):
    w = tokens.pivot(index="iso_script", columns="model", values="token_count")
    order = tokens.drop_duplicates("iso_script").sort_values("cc_spk_rank").iso_script.tolist()
    return (C.cumulative_stat(w, order, C.gini, start=2), C.cumulative_stat(w, order, C.max_min_ratio, start=2))


def _compare(tokens, gini_ref, ratio_ref):
    g, r = _reproduce(tokens)
    for ours, ref, col in ((g, gini_ref, "gini"), (r, ratio_ref, "max_min_ratio")):
        theirs = ref.pivot(index="N", columns="model", values=col)
        assert list(ours.index) == list(theirs.index) == list(range(2, 204))
        assert (ours.reindex_like(theirs) - theirs).abs().max().max() < 1e-9
        # the long export has exactly the published schema and values
        lg = X.curve_long(ours, col).merge(ref, on=["model", "N"], suffixes=("_ours", ""))
        assert list(X.curve_long(ours, col).columns) == ["model", "N", col]
        assert (lg[col + "_ours"] - lg[col]).abs().max() < 1e-9


def test_reproduces_published_tables_sample():
    """Always runs: three tokenizers, using the committed fixtures."""
    f = HERE / "fixtures"
    _compare(pd.read_csv(f / "upstream_token_counts_sample.csv"), pd.read_csv(f / "upstream_gini_sample.csv"),
             pd.read_csv(f / "upstream_ratio_sample.csv"))


@pytest.mark.skipif(not (RAW / "gini_flores200.csv").exists(), reason="run scripts/download_data.py for the full check")
def test_reproduces_published_tables_all_tokenizers():
    """All 60 tokenizers, using the files downloaded at the pinned upstream commit."""
    tok = pd.read_csv(RAW / "flores200_token_counts_langinfo.csv")
    _compare(tok[["model", "iso_script", "token_count", "cc_spk_rank"]], pd.read_csv(RAW / "gini_flores200.csv"),
             pd.read_csv(RAW / "ratio_flores200.csv"))
