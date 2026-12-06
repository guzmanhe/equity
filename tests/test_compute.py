import math

import numpy as np
import pandas as pd
import pytest

from equitylib import compute as C


def test_gini_known_values():
    assert C.gini([1, 1, 1, 1]) == pytest.approx(0.0)
    assert C.gini([0, 0, 0, 1]) == pytest.approx(0.75)          # (n-1)/n for one non-zero value
    assert C.gini([1, 2, 3, 4]) == pytest.approx(0.25)
    with pytest.raises(ValueError):
        C.gini([0, 0])
    with pytest.raises(ValueError):
        C.gini([-1, 2])


def test_max_min_ratio():
    assert C.max_min_ratio([2, 4, 8]) == 4
    assert math.isinf(C.max_min_ratio([0, 3]))
    assert math.isnan(C.max_min_ratio([]))


def _wide():
    return pd.DataFrame({"a": [100.0, 50.0, 0.0], "b": [60.0, 60.0, 60.0]}, index=["l1", "l2", "l3"])


def test_mean_gap_is_best_minus_mean_over_scale():
    g = C.mean_gap(_wide(), scale=100)
    assert g["a"] == pytest.approx((100 - 50) / 100)             # best 100, mean 50
    assert g["b"] == pytest.approx(0.0)                          # perfectly even model
    assert C.gap_by_language(_wide()).loc["l3", "a"] == 100


def test_cumulative_gap_and_mean():
    w = _wide()
    order = ["l1", "l2", "l3"]
    cm = C.cumulative_mean(w, order)
    assert cm["a"].tolist() == pytest.approx([100.0, 75.0, 50.0])
    cg = C.cumulative_gap(w, order, scale=100)
    assert cg["a"].tolist() == pytest.approx([0.0, 0.25, 0.5])   # starts at 0, ends at the full-set gap
    assert cg["a"].iloc[-1] == pytest.approx(C.mean_gap(w, 100)["a"])
    with pytest.raises(KeyError):
        C.cumulative_mean(w, ["l1", "zzz"])


def test_cumulative_stat_matches_scalar_function():
    w = pd.DataFrame({"t": [1.0, 2.0, 3.0, 10.0]}, index=list("abcd"))
    cs = C.cumulative_stat(w, list("abcd"), C.gini)
    assert cs.index.tolist() == [2, 3, 4]
    assert cs["t"].iloc[-1] == pytest.approx(C.gini([1, 2, 3, 10]))


def _info():
    return pd.DataFrame({"cc_spk_rank": [1, 2, 3, 9], "iso_639_3": ["eng", "ben", "por", "zho"]},
                        index=["eng_Latn", "ben_Beng", "por_Latn", "zho_Hans"])


def test_language_order_exact_and_alphabetical_tail():
    o = C.language_order(["por_Latn", "xxx_Latn", "ben_Beng", "aaa_Latn"], _info(), near=False)
    assert o.lang.tolist() == ["ben_Beng", "por_Latn", "aaa_Latn", "xxx_Latn"]
    assert o.match_type.tolist() == ["exact", "exact", "none", "none"]


def test_language_order_near_matches():
    o = C.language_order(["ben_Latn", "por_Latn_braz1246", "cmn_Hans", "por_Latn", "qqq_Latn"], _info(), near=True)
    got = o.set_index("lang")
    assert got.loc["ben_Latn", "matched_to"] == "ben_Beng" and got.loc["ben_Latn", "match_type"] == "near"
    assert got.loc["por_Latn_braz1246", "matched_to"] == "por_Latn"
    assert got.loc["cmn_Hans", "matched_to"] == "zho_Hans"      # macrolanguage member, same script
    assert o.lang.iloc[-1] == "qqq_Latn"                         # unmatched goes last
    # a near match ranks right after the exact match it ties with
    assert o.lang.tolist().index("por_Latn") < o.lang.tolist().index("por_Latn_braz1246")


def test_pareto_frontier():
    d = pd.DataFrame({"cost": [1, 2, 3, 3], "gap": [0.5, 0.2, 0.3, 0.1]})
    f = C.pareto_frontier(d, "cost", "gap")
    assert f.tolist() == [True, True, False, True]
    f2 = C.pareto_frontier(d, "cost", "gap", x_better="high")    # higher x is better now
    assert f2.tolist() == [False, False, False, True]


def test_spearman_and_summary():
    assert C.spearman(pd.Series([1, 2, 3, 4]), pd.Series([10, 20, 30, 40])) == pytest.approx(1.0)
    assert C.spearman(pd.Series([1, 2, 3, 4]), pd.Series([4, 3, 2, 1])) == pytest.approx(-1.0)
    s = C.distribution_summary(pd.DataFrame({"m": [0.0, 0.0, 0.5, 1.0]}))
    assert s.loc["m", "n_zero"] == 2 and s.loc["m", "median"] == 0.25
    assert C.share_below(pd.DataFrame({"m": [0.1, 0.5, 0.9]}), 0.5)["m"] == pytest.approx(1 / 3)
