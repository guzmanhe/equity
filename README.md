# equity

Language-equity analysis of the fgeval `main-2026-11` run (FLORES-200 English to X, 16 models), and how it relates to tokenization equity from the clear-coalition-ai `token-cost-equity` repository.

All results are **English to X**. The X to English per-model results (`x2en-2026-12`) were not yet published when this was written; `results/cumulative_xen_vs_enx.*` uses only the pooled per-language X to English means from the `sotm-2026-12` folder.

## Metrics

- **pass@1**: a sentence passes if its sentence-level chrF++ is above 50 (0.5 on a 0 to 1 scale); first sample only. Per-language pass rate = passes / scored sentences (about 100).
- **1-AUC** (chrF++): per model, mean over languages of (best-language chrF++ minus the language's chrF++) / 100.
- **1-AUC2**: the same on pass rates: mean over the language set of (best pass rate in the set minus the language's pass rate). Equals best pass rate minus mean pass rate.
- **Cumulative curves**: languages are added in the token-cost-equity `cc_spk_rank` order (Common Crawl pages, then speakers). English is not a target and `ajp_Arab` has no rank there, so N runs to 202.
- **Tokenization equity**: Gini and max/min ratio of per-language FLORES token counts, over the same 202 languages. Five models use a related model's tokenizer as a stand-in (flagged `proxy` in `results/token_vs_perf_equity.csv`).
- **Cost**: final-attempt OpenRouter spend per 1,000 FLORES translations.

## Layout

- `code/`: scripts and HTML templates. Each script's docstring has its usage.
- `results/`: interactive charts (`*.html`, self-contained), PNG snapshots, and the CSVs behind them.

| script | produces |
|---|---|
| `gap_auc.py` | per-model 1-AUC on chrF++ |
| `pass_at_1.py` | per-language pass rates, pass@1 distributions |
| `pass_vs_languages.py` | average pass% as languages are added |
| `auc2_vs_languages.py` | 1-AUC2 as languages are added |
| `plot_gap_vs_cost.py`, `plot_gap_vs_quality.py`, `plot_pass_vs_auc2.py` | scatter plots |
| `tokenization_vs_performance_equity.py`, `plot_tokenization_vs_performance.py` | tokenization vs performance equity (`--metric gini\|max_min`, `--y auc2\|chrf_ratio\|err_ratio`) |
| `cumulative_xen.py` | pooled x to en vs en to x cumulative chrF++ |

## GMMLU and Bouquet (first pass)

- `code/gmmlu_analysis.py` -> `results/gmmlu/`: Global-MMLU Lite accuracy per model and language, accuracy gap, cumulative curve in resource order, CS vs CA gap, agreement with FLORES.
- `code/bouquet_analysis.py` -> `results/bouquet/`: the facebook/bouquet `mt_benchmark_micro` scores (10 models, 1,062 pairs each, one sentence per pair), by direction, metric agreement, and a cross-check against FLORES. The Bouquet input files are not included; download them from the Space at `data/mt_benchmark_micro/`.
- `code/bouquet_cumulative.py` -> `results/bouquet/bouquet_cumulative_{xeng,engx}.*`: average pass% (chrF++ > 50) as Bouquet languages are added. Languages matching the token-cost-equity `cc_spk_rank` list come first in that order (143 exact plus 15 near matches: dialect tag, same language in another script, or macrolanguage member; each is listed with its target in `bouquet_language_order.csv`); the 116 unmatched languages follow alphabetically.

## Inputs (not included)

The raw data is a gated Hugging Face dataset with redistribution terms, so it is not in this repository. To rerun, obtain these yourself:

- `African-Languages-Lab/fgeval-main-2026-11`: `main-2026-11/derived/output_features.parquet`, `derived/scores/mt_by_direction.csv`, `store/store.sqlite.zst` (for cost), and `sotm-2026-12/results/figures/direction_languages.csv`.
- `clear-coalition-ai/token-cost-equity`: `02_output_model_experiments/flores200_token_counts_langinfo.csv`.

Dependencies: Python 3 with `pandas`, `numpy`, `pyarrow`, `zstandard`.

## Caveats

- Low 1-AUC does not mean good translation: a model with a weak best language shows a small gap.
- `claude-fable-5.2` and `claude-opus-5.5` reproduce English FLORES references verbatim in X to English output, so their X to English scores largely reflect recall.
- `mistral-large-4-0` is excluded (failed its pilot).
