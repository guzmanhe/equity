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
                per (model, target language), direction en-x. ``pass_rate_T`` = share of the language's
                first-sample sentences with sentence chrF++ > T (n = sentences)
gmmlu           accuracy, acc_cs, acc_ca, unparseable_rate per (model, language)
cost            usd_total (all attempts, retries included) and usd_per_1k_translations per model
tokens          token_count per (tokenizer, language) for the tokenizers used by the evaluated models
tokenizer_map   evaluated model -> tokenizer (label), value 1 = same model id, 0 = related-model proxy
sotm_pooled     en_x, x_en per language, mean over the 12 models without memorised references
sotm_class      class_score per (model, Joshi class); label = ``joshi_<k>``; direction en-x or x-en or gmmlu
bouquet         chrfpp, metricx, glotlid_score, glotlid_x_metricx per (model, language pair), n = 1
"""
from __future__ import annotations

import glob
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

# Evaluated model -> tokenizer entry in token-cost-equity. exact = same model id; proxy = a related model's
# tokenizer used as a stand-in (not verified to be identical).
TOKENIZER_MAP = {
    "anthropic/claude-fable-5.2": ("claude-fable-5-2", "exact"),
    "anthropic/claude-opus-5.5": ("claude-opus-5-5", "exact"),
    "cohere/command-a-plus": ("CohereLabs/command-a-plus-05-2026-bf16", "exact"),
    "deepseek/deepseek-v4-pro-0813": ("deepseek-ai/DeepSeek-V4-Pro-0813", "exact"),
    "google/gemini-4-carbon": ("gemini-4-carbon", "exact"),
    "meta/muse-spark-open": ("meta-models/Muse-Spark-Open-816B-A42B", "exact"),
    "meta/muse-wonder": ("muse-wonder-1.0", "exact"),
    "openai/gpt-6-astra": ("gpt-6-astra", "exact"),
    "x-ai/grok-4.7": ("grok-4.7", "exact"),
    "moonshotai/kimi-k3.1-pro": ("moonshotai/Kimi-K3.1-Pro", "exact"),
    "z-ai/glm-5.3": ("zai-org/GLM-5.3", "exact"),
    "z-ai/glm-5.3-prime": ("zai-org/GLM-5.3", "proxy"),
    "google/gemini-4-argon": ("gemini-4-carbon", "proxy"),
    "qwen/qwen3.8-max-0902": ("Qwen/Qwen3.8-27B", "proxy"),
    "qwen/qwen3.8-max-prime": ("Qwen/Qwen3.8-27B", "proxy"),
    "minimax/minimax-m3": ("MiniMaxAI/MiniMax-M3.1-Flash", "proxy"),
}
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


def flores_rows(mt: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
    """FLORES en->X: corpus-level scores from mt_by_direction plus sentence-level pass rates at several thresholds."""
    scores = _long(mt, "flores", ["model_id", "lang", "n"],
                   ["chrfpp", "spbleu", "fail_rate", "flagged_rate", "chrfpp_clean_subset"], direction="en-x")
    f = feats[(feats.task == "flores") & (feats.repeat_idx == 0)]
    parts = []
    for t in THRESHOLDS:
        g = (f.assign(p=f.sent_chrfpp > t).groupby(["model_id", "lang"])
             .agg(value=("p", "mean"), n=("p", "size")).reset_index())
        parts.append(g.assign(metric=f"pass_rate_{t}"))
    return pd.concat([scores, _block("flores", pd.concat(parts, ignore_index=True), direction="en-x")], ignore_index=True)


def gmmlu_rows(mc: pd.DataFrame) -> pd.DataFrame:
    return _long(mc, "gmmlu", ["model_id", "lang", "n"], ["accuracy", "acc_cs", "acc_ca", "unparseable_rate"])


def cost_rows(cost: pd.DataFrame) -> pd.DataFrame:
    n = FLORES_SENTENCES_PER_LANGUAGE * 203
    c = cost[["model_id", "usd"]]
    return pd.concat([_block("cost", c.assign(metric="usd_total", value=c["usd"], n=n)),
                      _block("cost", c.assign(metric="usd_per_1k_translations", value=c["usd"] / n * 1000, n=n))],
                     ignore_index=True)


def token_rows(tok: pd.DataFrame) -> pd.DataFrame:
    used = {t for t, _ in TOKENIZER_MAP.values()}
    t = tok[tok["model"].isin(used)].rename(columns={"iso_script": "lang"})   # `model` = tokenizer name here
    rows = _block("tokens", t.assign(metric="token_count", value=t["token_count"]))
    maps = pd.DataFrame([dict(model_id=m, label=name, note=kind, value=1.0 if kind == "exact" else 0.0, metric="uses_tokenizer")
                         for m, (name, kind) in TOKENIZER_MAP.items()])
    return pd.concat([rows, _block("tokenizer_map", maps)], ignore_index=True)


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
def build(raw_dir: str | Path = "data/raw") -> pd.DataFrame:
    """Read the raw files under ``raw_dir`` and return the consolidated long table."""
    raw = Path(raw_dir)
    hf = raw / "hf"
    tok = pd.read_csv(raw / "github" / "flores200_token_counts_langinfo.csv")
    feats = pd.read_parquet(hf / "output_features.parquet",
                            columns=["model_id", "task", "lang", "repeat_idx", "sent_chrfpp", "joshi_class"])
    mt = pd.read_csv(hf / "mt_by_direction.csv")
    mc = pd.read_csv(hf / "mc_by_language.csv")
    cost = pd.read_csv(hf / "cost_quality_flores.csv")
    dl = pd.read_csv(hf / "direction_languages.csv")
    rc = pd.read_csv(hf / "resource_cliff.csv")

    parts = [language_rows(tok, feats[feats.task == "flores"]), flores_rows(mt, feats), gmmlu_rows(mc),
             cost_rows(cost), token_rows(tok), sotm_rows(dl, rc), bouquet_rows(raw)]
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
