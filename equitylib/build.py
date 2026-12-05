"""Consolidate all raw sources into ONE tidy long table (``data/equity_dataset.csv.gz``).

Schema (one measurement per row)
--------------------------------
source     which table the row belongs to (see below)
direction  ``en-x`` | ``x-en`` | ``x-eng`` | ``eng-x`` | ``other`` | ``""``
model      model id (fgeval ``lab/name``; Bouquet models are bare names; tokenizers use the repo's names)
lang       FLORES-style code (Global-MMLU rows use the 2-letter Global-MMLU code)
src_lang, tgt_lang   only for Bouquet pairs
metric     what was measured
value      the number
n          sample size behind the number (sentences, questions, ...) when known
label      text attached to the row (language name, tokenizer name, ...)
note       extra text (match type, ISO code, ...)

Sources and their metrics
-------------------------
language        cc_spk_rank (label = name, note = ISO 639-3), joshi_class; one row per language
language_map    Global-MMLU code -> FLORES code (``lang`` = GMMLU code, ``label`` = FLORES code)
flores          chrfpp, spbleu, fail_rate, flagged_rate, chrfpp_clean_subset, pass_rate_{30,40,50,60}
                per (model, language). Direction ``en-x`` (lang = target), ``x-en`` (lang = source language) and
                ``en-x-reroute`` (the two models re-run on their new providers; scores only).
                ``pass_rate_T`` = share of the language's first-sample sentences with sentence chrF++ > T
gmmlu           accuracy, acc_cs, acc_ca, unparseable_rate per (model, language)
cost            usd_total (all attempts, retries included) and usd_per_1k_translations per model and direction
reference_match exact_match_rate: share of a model's outputs identical to the English FLORES reference (label = Joshi
                class or ``all``); high values in direction ``x-en`` mean the model recalls the references
tokens          token_count per (tokenizer, language) for the tokenizers used by the evaluated models
tokenizer_map   evaluated model -> tokenizer (label), value 1 = same model id, 0 = related-model proxy; from data/model_aliases.csv
model_alias     evaluated model -> Bouquet model name (label), where the model is in both benchmarks
cost_lang       realised cost per sentence by model and language (usd_per_sentence for the final attempts, with retries,
                and billed prompt / completion / reasoning tokens per sentence), direction en-x or x-en; for en-x the cost
                of writing the language, for x-en the cost of reading it
model_size      params_total_b, params_active_b (billions) from data/model_sizes.csv, where known
provenance      upstream revision each source was downloaded at (metric ``revision``, label = commit, note = repo)
sotm_pooled     en_x, x_en per language, mean over the 12 models without memorised references
sotm_class      class_score per (model, Joshi class); label = ``joshi_<k>``; direction en-x or x-en or gmmlu
bouquet         chrfpp, metricx, glotlid_score, glotlid_x_metricx per (model, language pair), n = 1
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["source", "direction", "model", "lang", "src_lang", "tgt_lang", "metric", "value", "n", "label", "note"]
THRESHOLDS = (30, 40, 50, 60)
DATASET_PATH = Path("data/equity_dataset.csv.gz")

# Global-MMLU Lite language -> FLORES-200 code (Arabic is Standard Arabic, Chinese is Simplified).
GMMLU_TO_FLORES = {"ar": "arb_Arab", "bn": "ben_Beng", "cs": "ces_Latn", "cy": "cym_Latn", "de": "deu_Latn",
                   "en": "eng_Latn", "es": "spa_Latn", "fr": "fra_Latn", "hi": "hin_Deva", "hu": "hun_Latn",
                   "id": "ind_Latn", "it": "ita_Latn", "ja": "jpn_Jpan", "ko": "kor_Hang", "my": "mya_Mymr",
                   "or": "ory_Orya", "pt": "por_Latn", "sk": "slk_Latn", "sq": "als_Latn", "sw": "swh_Latn",
                   "tg": "tgk_Cyrl", "yo": "yor_Latn", "zh": "zho_Hans"}

# Evaluated model -> tokenizer entry in token-cost-equity (and the Bouquet name where there is one) lives in
# data/model_aliases.csv: exact = same model id; proxy = a related model's tokenizer used as a stand-in (not verified
# to be identical). Add a row there when token-cost-equity gains a tokenizer for a model.
ALIASES_PATH = Path(__file__).resolve().parents[1] / "data" / "model_aliases.csv"


def load_aliases(path: str | Path = ALIASES_PATH) -> pd.DataFrame:
    a = pd.read_csv(path, keep_default_na=False)
    bad = set(a["match"]) - {"exact", "proxy"}
    if bad:
        raise ValueError(f"model_aliases.csv: match must be exact or proxy, got {bad}")
    return a


FLORES_SENTENCES_PER_LANGUAGE = 100


def _block(source: str, df: pd.DataFrame, **fixed) -> pd.DataFrame:
    """Shape a frame into the long schema (``model_id`` is accepted as an alias for ``model``)."""
    df = df.copy()
    if "model_id" in df.columns and "model" not in df.columns:
        df = df.rename(columns={"model_id": "model"})
    out = pd.DataFrame({c: df[c] if c in df.columns else "" for c in COLUMNS})
    for k, v in fixed.items():
        out[k] = v
    out["value"] = pd.to_numeric(out["value"], errors="coerce")
    out["source"] = source
    return out[COLUMNS]


def _long(df: pd.DataFrame, source: str, ids: list[str], metrics: list[str], **fixed) -> pd.DataFrame:
    m = df.melt(id_vars=ids, value_vars=metrics, var_name="metric", value_name="value")
    return _block(source, m, **fixed)


# ------------------------------------------------------------------ individual sources
def language_rows(tok: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
    """Language metadata: resource rank (token-cost-equity), name, ISO code, Joshi class, GMMLU code map."""
    info = tok.drop_duplicates("iso_script").rename(columns={"iso_script": "lang"})
    ranks = info.assign(metric="cc_spk_rank", value=info["cc_spk_rank"], label=info["name"], note=info["iso_639_3"])
    j = feats.dropna(subset=["joshi_class"]).drop_duplicates("lang")[["lang", "joshi_class"]].copy()
    j["value"] = pd.to_numeric(j["joshi_class"], errors="coerce")
    j = j.dropna(subset=["value"]).assign(metric="joshi_class")
    maprows = pd.DataFrame([dict(lang=k, label=v, metric="flores_code", value=np.nan) for k, v in GMMLU_TO_FLORES.items()])
    return pd.concat([_block("language", ranks), _block("language", j), _block("language_map", maprows)], ignore_index=True)


def flores_rows(mt: pd.DataFrame, feats: pd.DataFrame | None = None, direction: str = "en-x") -> pd.DataFrame:
    """FLORES scores per (model, language): corpus-level scores from mt_by_direction and, when sentence-level features
    are given, pass rates at several chrF++ thresholds. ``lang`` is the target language for ``en-x`` and the source
    language for ``x-en``; ``en-x-reroute`` is the English-to-X re-run of the two re-routed models (scores only)."""
    scores = _long(mt, "flores", ["model_id", "lang", "n"],
                   ["chrfpp", "spbleu", "fail_rate", "flagged_rate", "chrfpp_clean_subset"], direction=direction)
    if feats is None:
        return scores
    f = feats[(feats.task == "flores") & (feats.repeat_idx == 0)]
    parts = []
    for t in THRESHOLDS:
        g = (f.assign(p=f.sent_chrfpp > t).groupby(["model_id", "lang"])
             .agg(value=("p", "mean"), n=("p", "size")).reset_index())
        parts.append(g.assign(metric=f"pass_rate_{t}"))
    return pd.concat([scores, _block("flores", pd.concat(parts, ignore_index=True), direction=direction)], ignore_index=True)


def gmmlu_rows(mc: pd.DataFrame) -> pd.DataFrame:
    return _long(mc, "gmmlu", ["model_id", "lang", "n"], ["accuracy", "acc_cs", "acc_ca", "unparseable_rate"])


def cost_rows(cost: pd.DataFrame, direction: str = "en-x") -> pd.DataFrame:
    n = FLORES_SENTENCES_PER_LANGUAGE * 203
    c = cost[["model_id", "usd"]]
    return pd.concat([_block("cost", c.assign(metric="usd_total", value=c["usd"], n=n), direction=direction),
                      _block("cost", c.assign(metric="usd_per_1k_translations", value=c["usd"] / n * 1000, n=n), direction=direction)],
                     ignore_index=True)


def reference_rows(ref: pd.DataFrame, direction: str) -> pd.DataFrame:
    """How often a model's output equals the English FLORES reference verbatim (share of outputs, by Joshi class)."""
    cols = [c for c in ref.columns if c not in ("model_id", "n")]
    m = ref.melt(id_vars=["model_id", "n"], value_vars=cols, var_name="label", value_name="value")
    return _block("reference_match", m.assign(metric="exact_match_rate"), direction=direction)


def cost_language_rows(raw: Path) -> pd.DataFrame:
    """Realised cost per sentence by model and language (aggregated from the run databases by
    :mod:`equitylib.storeagg`): ``usd_per_sentence`` (final attempts), ``usd_per_sentence_all_attempts`` (retries
    included) and billed tokens per sentence (prompt, completion, reasoning; the cost already includes reasoning tokens)."""
    parts = []
    for direction, name in (("en-x", "cost_by_language_enx.csv"), ("x-en", "cost_by_language_xen.csv")):
        p = raw / "hf" / name
        if not p.exists():
            raise FileNotFoundError(f"{p} not found: run scripts/download_data.py (it aggregates the run databases)")
        d = pd.read_csv(p)
        d["usd_per_sentence"] = d["cost_final_usd"] / d["n_cost_known"]
        d["usd_per_sentence_all_attempts"] = d["cost_all_attempts_usd"] / d["n_requests"]
        for tok in ("prompt_tokens", "completion_tokens", "reasoning_tokens"):
            d[tok + "_per_sentence"] = d[tok] / d["n_requests"]
        d["cost_known_share"] = d["n_cost_known"] / d["n_requests"]
        d["n"] = d["n_requests"]
        m = ["usd_per_sentence", "usd_per_sentence_all_attempts", "prompt_tokens_per_sentence", "completion_tokens_per_sentence",
             "reasoning_tokens_per_sentence", "cost_known_share"]
        parts.append(_long(d, "cost_lang", ["model", "lang", "n"], m, direction=direction))
    return pd.concat(parts, ignore_index=True)


SIZES_PATH = Path(__file__).resolve().parents[1] / "data" / "model_sizes.csv"


def size_rows(path: str | Path = SIZES_PATH) -> pd.DataFrame:
    """Model sizes in billions of parameters from data/model_sizes.csv (blank cells are skipped)."""
    s = pd.read_csv(path, keep_default_na=False)
    rows = []
    for r in s.itertuples():
        for col in ("params_total_b", "params_active_b"):
            v = getattr(r, col)
            if v != "":
                rows.append(dict(model=r.model, metric=col, value=float(v), label=r.source, note=r.note))
    return _block("model_size", pd.DataFrame(rows, columns=["model", "metric", "value", "label", "note"]))


def token_rows(tok: pd.DataFrame, aliases: pd.DataFrame) -> pd.DataFrame:
    """Token counts for the tokenizers the evaluated models use, plus the model -> tokenizer / Bouquet-name maps."""
    t = tok[tok["model"].isin(set(aliases["tokenizer"]))].rename(columns={"iso_script": "lang"})   # `model` = tokenizer name
    rows = _block("tokens", t.assign(metric="token_count", value=t["token_count"]))
    maps = aliases.assign(model_id=aliases["model"], label=aliases["tokenizer"], note=aliases["match"],
                          value=(aliases["match"] == "exact").astype(float), metric="uses_tokenizer")
    bq = aliases[aliases["bouquet_model"] != ""].assign(model_id=lambda x: x["model"], label=lambda x: x["bouquet_model"],
                                                        metric="bouquet_model", value=np.nan)
    return pd.concat([rows, _block("tokenizer_map", maps), _block("model_alias", bq)], ignore_index=True)


def provenance_rows(raw: Path) -> pd.DataFrame:
    """Which upstream revisions the data came from (recorded by the downloader, else the pinned revisions)."""
    from . import pins
    p = raw / "PROVENANCE.json"
    prov = json.loads(p.read_text()) if p.exists() else {
        "fgeval_dataset": {"repo": "African-Languages-Lab/fgeval-main-2026-11", "revision": pins.FGEVAL_REV, "url": ""},
        "bouquet_space": {"repo": "facebook/bouquet", "revision": pins.BOUQUET_REV, "url": ""},
        "token_cost_equity": {"repo": "clear-coalition-ai/token-cost-equity", "revision": pins.TOKEN_COST_EQUITY_REV, "url": ""}}
    return _block("provenance", pd.DataFrame([dict(model=k, metric="revision", label=v["revision"], note=v["repo"]) for k, v in prov.items()]))


def sotm_rows(direction_languages: pd.DataFrame, resource_cliff: pd.DataFrame) -> pd.DataFrame:
    p = direction_languages.melt(id_vars=["lang"], value_vars=["en_x", "x_en"], var_name="metric", value_name="value")
    p = _block("sotm_pooled", p.assign(model="pooled-12-models"))
    task_dir = {"flores_en_x": "en-x", "flores_x_en": "x-en", "gmmlu": "gmmlu"}
    c = resource_cliff.assign(direction=resource_cliff["task"].map(task_dir), metric="class_score",
                              value=resource_cliff["score"], label=resource_cliff["joshi"].map(lambda j: f"joshi_{int(j)}"))
    return pd.concat([p, _block("sotm_class", c)], ignore_index=True)


def bouquet_rows(raw: Path) -> pd.DataFrame:
    parts = []
    for f in sorted(glob.glob(str(raw / "bouquet" / "*" / "scores.csv"))):
        d = pd.read_csv(f)
        d["model_id"] = os.path.basename(os.path.dirname(f)).replace("__default", "")
        d["direction"] = np.select([d.tgt_lang == "eng_Latn", d.src_lang == "eng_Latn"], ["x-eng", "eng-x"], "other")
        d["lang"] = np.select([d.direction == "x-eng", d.direction == "eng-x"], [d.src_lang, d.tgt_lang], "")
        parts.append(_long(d, "bouquet", ["model_id", "direction", "lang", "src_lang", "tgt_lang", "n"],
                           ["chrfpp", "metricx", "glotlid_score", "glotlid_x_metricx"]))
    return pd.concat(parts, ignore_index=True)


# ------------------------------------------------------------------ entry point
def build(raw_dir: str | Path = "data/raw", aliases: str | Path = ALIASES_PATH) -> pd.DataFrame:
    """Read the raw files under ``raw_dir`` and return the consolidated long table."""
    raw = Path(raw_dir)
    hf = raw / "hf"
    cols = ["model_id", "task", "lang", "repeat_idx", "sent_chrfpp", "joshi_class"]
    tok = pd.read_csv(raw / "github" / "flores200_token_counts_langinfo.csv")
    feats = pd.read_parquet(hf / "output_features.parquet", columns=cols)
    x2en_feats = pd.read_parquet(hf / "x2en_output_features.parquet", columns=cols)
    parts = [language_rows(tok, feats[feats.task == "flores"]),
             flores_rows(pd.read_csv(hf / "mt_by_direction.csv"), feats, "en-x"),
             flores_rows(pd.read_csv(hf / "x2en_mt_by_direction.csv"), x2en_feats, "x-en"),
             flores_rows(pd.read_csv(hf / "en2x_reroute_mt_by_direction.csv"), None, "en-x-reroute"),
             gmmlu_rows(pd.read_csv(hf / "mc_by_language.csv")),
             cost_rows(pd.read_csv(hf / "cost_quality_flores.csv"), "en-x"),
             cost_rows(pd.read_csv(hf / "x2en_cost_quality_flores.csv"), "x-en"),
             reference_rows(pd.read_csv(hf / "main_reference_exact_match.csv"), "en-x"),
             reference_rows(pd.read_csv(hf / "x2en_reference_exact_match.csv"), "x-en"),
             token_rows(tok, load_aliases(aliases)), cost_language_rows(raw), size_rows(),
             sotm_rows(pd.read_csv(hf / "direction_languages.csv"), pd.read_csv(hf / "resource_cliff.csv")),
             bouquet_rows(raw), provenance_rows(raw)]
    df = pd.concat(parts, ignore_index=True)
    df["value"] = df["value"].round(6)
    return df.sort_values(["source", "direction", "model", "lang", "src_lang", "tgt_lang", "metric"],
                          kind="stable", ignore_index=True)


def write(df: pd.DataFrame, path: str | Path = DATASET_PATH) -> Path:
    """Write the dataset as a deterministic gzip CSV (fixed mtime, so reruns give identical bytes)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, compression={"method": "gzip", "mtime": 0, "compresslevel": 9})
    return path
