import pandas as pd
import pytest

from equitylib import build as B
from equitylib import config, export as X, pins


def test_aliases_table_is_valid():
    a = B.load_aliases()
    assert a.model.is_unique and set(a.match) <= {"exact", "proxy"}
    assert len(a) == 16
    assert (a[a.match == "proxy"].note != "").all()            # every proxy says what it stands in for


def test_aliases_rejects_bad_match(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text("model,tokenizer,match,bouquet_model,note\nm,t,maybe,,\n")
    with pytest.raises(ValueError):
        B.load_aliases(p)


def test_curve_long_matches_upstream_schema():
    c = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, None]}, index=pd.RangeIndex(2, 4, name="N"))
    long = X.curve_long(c, "gini")
    assert list(long.columns) == ["model", "N", "gini"]
    assert long.to_dict("records") == [{"model": "a", "N": 2, "gini": 1.0}, {"model": "a", "N": 3, "gini": 2.0},
                                       {"model": "b", "N": 2, "gini": 3.0}]       # NaN dropped


def test_per_language_long_uses_iso_script():
    w = pd.DataFrame({"m": [0.5, 0.7]}, index=["fra_Latn", "deu_Latn"])
    assert list(X.per_language_long(w, "pass_rate").columns) == ["model", "iso_script", "pass_rate"]


def test_pins_are_complete():
    assert all(len(v) == 40 for k, v in vars(pins).items() if k.endswith("_REV"))
    assert len(pins.SHA256) >= 19 and all(len(h) == 64 for h in pins.SHA256.values())


def test_project_root_env_override(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "load_env", lambda path=None: None)       # ignore any real .env
    monkeypatch.setenv("PROJECT_ROOT", str(tmp_path))
    assert config.project_root() == tmp_path.resolve()
    monkeypatch.delenv("PROJECT_ROOT")
    assert config.project_root() == config.REPO_ROOT                      # default: the repository root
