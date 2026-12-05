"""Checks on the cached consolidated dataset (skipped when the file is not in the repo)."""
from pathlib import Path

import pytest

from equitylib import io

DATA = Path(__file__).resolve().parents[1] / "data" / "equity_dataset.csv.gz"
pytestmark = pytest.mark.skipif(not DATA.exists(), reason="dataset file not present")


@pytest.fixture(scope="module")
def df():
    return io.load(DATA)


def test_schema_and_sources(df):
    assert list(df.columns) == ["source", "direction", "model", "lang", "src_lang", "tgt_lang", "metric", "value", "n", "label", "note"]
    assert {"flores", "gmmlu", "bouquet", "tokens", "cost", "language"} <= set(df.source)


def test_languages_and_ranks(df):
    L = io.languages(df)
    assert len(L) == 203 and L.cc_spk_rank.is_unique and L.index[0] == "eng_Latn"


def test_flores_is_complete_for_scored_models(df):
    w = io.full_models(io.wide(df, "flores", "chrfpp", "en-x"))
    assert w.shape[1] == 16                       # mistral-large-4-0 (18 languages) is dropped
    assert w.notna().sum().min() >= 202           # every scored model covers all ranked languages
    v = io.wide(df, "flores", "pass_rate_50", "en-x").stack().dropna()
    assert v.between(0, 1).all()


def test_every_tokenizer_in_the_map_has_counts(df):
    tm = io.tokenizer_map(df)
    t = io.wide(df, "tokens", "token_count")
    assert set(tm.tokenizer) <= set(t.columns)
