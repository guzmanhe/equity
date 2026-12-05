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


def test_x_en_run_is_complete_and_matches_the_language_set(df):
    en_x = io.full_models(io.wide(df, "flores", "chrfpp", "en-x"))
    x_en = io.full_models(io.wide(df, "flores", "chrfpp", "x-en"))
    assert x_en.shape[1] == 16 and set(x_en.columns) == set(en_x.columns)
    assert x_en.notna().sum().min() >= 202
    assert set(x_en.index) == set(en_x.index)                 # the same languages are scored in both directions


def test_models_that_reproduce_the_references_are_flagged(df):
    from analyses import _common as K
    assert K.flagged(df, "en-x") == set()
    assert K.flagged(df, "x-en") == {"anthropic/claude-fable-5.2", "anthropic/claude-opus-5.5"}


def test_reroute_run_covers_the_two_models_that_changed_provider(df):
    rr = io.wide(df, "flores", "chrfpp", "en-x-reroute")
    assert set(rr.columns) == {"deepseek/deepseek-v4-pro-0813", "google/gemini-4-argon"}
    assert rr.notna().all().all()


def test_cost_exists_for_both_directions(df):
    for d in ("en-x", "x-en"):
        c = io.select(df, "cost", "usd_per_1k_translations", d)
        assert len(c) == 16 and (c.value > 0).all()


def test_provenance_records_the_pinned_revisions(df):
    from equitylib import pins
    p = io.provenance(df).set_index("source").revision
    assert p["fgeval_dataset"] == pins.FGEVAL_REV and p["bouquet_space"] == pins.BOUQUET_REV
    assert p["token_cost_equity"] == pins.TOKEN_COST_EQUITY_REV


def test_cost_per_language_covers_every_model_and_language(df):
    for d in ("en-x", "x-en"):
        c = io.wide(df, "cost_lang", "usd_per_sentence", d)
        assert c.shape[1] == 16 and c.shape[0] >= 202 and (c.stack().dropna() > 0).all()
        assert io.wide(df, "cost_lang", "cost_known_share", d).stack().min() > 0.99      # costs are reported for (almost) every request


def test_cost_per_language_agrees_with_the_published_cost_table(df):
    """Mean per-language cost per 1,000 sentences must rank the models like the published total spend."""
    from equitylib import compute as C
    for d in ("en-x", "x-en"):
        ours = io.wide(df, "cost_lang", "usd_per_sentence", d).mean() * 1000
        pub = io.select(df, "cost", "usd_per_1k_translations", d).set_index("model")["value"].reindex(ours.index)
        assert C.spearman(ours, pub) > 0.98
        assert ((ours / pub) > 0.7).all() and ((ours / pub) < 1.1).all()                 # final attempts only: a bit below all attempts


def test_model_sizes_come_from_the_csv(df):
    s = io.model_sizes(df)
    assert s["meta/muse-spark-open"] == 816 and io.model_sizes(df, "params_active_b")["meta/muse-spark-open"] == 42


def test_interaction_tables_and_representative_model(df):
    from analyses import _common as K
    from analyses import a08_interactions as A8
    tabs = {d: A8.model_table(df, d) for d in K.DIRECTIONS}
    fl = {d: K.flagged(df, d) for d in K.DIRECTIONS}
    for d, (t, perf, cost) in tabs.items():
        assert len(t) == 16 and perf.shape == cost.shape and t.cost_gini.between(0, 1).all()
    rep = A8.choose_representative(tabs, fl)
    assert rep not in fl["x-en"]
    assert all(tabs[d][0].loc[rep, "reasoning_to_completion_tokens"] < 0.10 for d in K.DIRECTIONS)
