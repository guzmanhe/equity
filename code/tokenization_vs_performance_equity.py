#!/usr/bin/env python3
"""Join tokenization equity (token-cost-equity repo) with performance equity (1-AUC2, pass-rate gap).

Tokenization equity: Gini coefficient of per-language FLORES token counts (same function as the repo's
token_count_equity_metrics.py), plus the max/min ratio. Computed over the SAME languages as the
performance metric (the 202 evaluated target languages) so both axes cover one language set.
Performance equity: 1-AUC2 over all 202 languages (out/auc2_vs_languages.csv, last row).

Each evaluated model is matched to a tokenizer entry in the repo's token counts. EXACT = same model id.
PROXY = a related model assumed to share the tokenizer; flagged in the output, check before relying on it.

usage: tokenization_vs_performance_equity.py token_counts_langinfo.csv auc2_vs_languages.csv pass_at_1_by_language.csv out.csv
"""
import sys

import numpy as np
import pandas as pd

tok_path, auc_path, pl_path, out = sys.argv[1:5]

# evaluated model -> (repo tokenizer entry, match type)
MAP = {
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


def gini(x):
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    return (2 * np.sum(np.arange(1, n + 1) * x)) / (n * x.sum()) - (n + 1) / n


tok = pd.read_csv(tok_path)
langs = set(pd.read_csv(pl_path).lang) & set(tok.iso_script)
tok = tok[tok.iso_script.isin(langs)]
auc = pd.read_csv(auc_path, index_col="N").iloc[-1]
pl = pd.read_csv(pl_path); pl = pl[pl.lang.isin(langs)]
avg = pl.groupby("model_id").pass_rate.mean() * 100

rows = []
for m, (t, kind) in MAP.items():
    v = tok[tok.model == t].set_index("iso_script").token_count
    assert len(v) == len(langs), (t, len(v), len(langs))
    rows.append(dict(model_id=m, tokenizer=t, match=kind, n_langs=len(v),
                     token_gini=round(gini(v), 4), token_max_min=round(v.max() / v.min(), 2),
                     one_minus_auc2=round(float(auc[m]), 4), avg_pass=round(float(avg[m]), 2)))
df = pd.DataFrame(rows).sort_values("token_gini")
df.to_csv(out, index=False)
print(df.to_string(index=False))
e = df[df.match == "exact"]
print(f"\ncorrelation token_gini vs 1-AUC2: exact only n={len(e)} r={e.token_gini.corr(e.one_minus_auc2):.2f}; "
      f"all n={len(df)} r={df.token_gini.corr(df.one_minus_auc2):.2f}")
print(f"Spearman exact: {e.token_gini.rank().corr(e.one_minus_auc2.rank()):.2f}, all: {df.token_gini.rank().corr(df.one_minus_auc2.rank()):.2f}")
print(f"token_gini vs avg_pass: exact r={e.token_gini.corr(e.avg_pass):.2f}, all r={df.token_gini.corr(df.avg_pass):.2f}")
