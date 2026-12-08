# equity

Language-equity analysis of multilingual model evaluations: how evenly do models perform across languages, what does evenness cost, and does it relate to how many tokens a language needs?

It combines four sources into **one file** and regenerates every table and figure from it:

| source | what | access |
|---|---|---|
| [`African-Languages-Lab/fgeval-main-2026-11`](https://huggingface.co/datasets/African-Languages-Lab/fgeval-main-2026-11) | FLORES-200 English to X (`main-2026-11`) and X to English (`x2en-2026-12`), 16 models and 203 languages each; Global-MMLU Lite (23 languages); the English-to-X re-run of two re-routed models (`en2x-reroute-2026-12`); pooled results from `sotm-2026-12` | gated: request access, then set `HF_TOKEN` |
| [`facebook/bouquet`](https://huggingface.co/spaces/facebook/bouquet) `mt_benchmark_micro` | 10 models, 1,062 language pairs each (one sentence per pair) | public |
| [`clear-coalition-ai/token-cost-equity`](https://github.com/clear-coalition-ai/token-cost-equity) | tokens per language and tokenizer, and the language ranking `cc_spk_rank` | public |

## Quick start

```bash
pip install -r requirements.txt
python run_all.py            # regenerates everything in results/ from the cached data/equity_dataset.csv.gz
```

`data/equity_dataset.csv.gz` (about 1 MB) is committed, so nothing needs downloading to reproduce the figures.

Configuration is read from the environment or a git-ignored `.env` (copy `.env.example`): `HF_TOKEN` for the gated dataset and, optionally, `PROJECT_ROOT` (default: the repository root).

```bash
export HF_TOKEN=<Hugging Face read token>      # or put it in .env; only needed to rebuild the dataset file
python run_all.py --refresh                    # rebuild data/equity_dataset.csv.gz from the raw data, then regenerate
python run_all.py --refresh --redownload       # also re-download the raw data first
python run_all.py --only a03_cumulative        # run one analysis
```

`run_all.py` recreates the dataset file by itself if it is missing. To run the steps separately:

```bash
python scripts/download_data.py        # raw data -> data/raw/ at the pinned revisions, checksum-verified (add --latest to move to newer upstream data;
                                       # --skip-stores skips the two run databases, about 0.7 GB, that cost per language is aggregated from)
python scripts/build_dataset.py        # data/raw -> data/equity_dataset.csv.gz (deterministic: same input, same bytes)
python run_all.py                      # data/equity_dataset.csv.gz -> results/
```

Walk through the analysis step by step, with a report at the end: [`notebooks/equity_walkthrough.ipynb`](notebooks/equity_walkthrough.ipynb) (already executed, so it renders on GitHub).

## Layout

```
data/equity_dataset.csv.gz   the single consolidated file (tidy long table), cached in the repo
data/model_aliases.csv       model -> tokenizer (exact or proxy) and Bouquet-name table
data/raw/                    raw downloads (git-ignored)
equitylib/                   the library
  compute.py                 ALL equity measures (pandas only; no I/O, no plotting)
  io.py                      load the dataset and slice it into wide frames
  build.py                   munging: raw sources -> the single file
  sources.py                 source registry and downloader
  storeagg.py                aggregates the run databases into cost per model and language
  plots.py                   shared matplotlib helpers
  export.py                  long-format exports in token-cost-equity's schema (model, N, metric)
  pins.py, config.py         pinned upstream revisions and file hashes; .env / PROJECT_ROOT handling
analyses/                    one module per analysis, all built on equitylib (each can be run on its own)
scripts/                     download_data.py, build_dataset.py
run_all.py                   regenerate all figures and tables
notebooks/                   step-by-step walkthrough and report
results/figures, results/tables, results/long   outputs (PNG, CSV, and long CSVs in the upstream schema)
tests/                       pytest for the equity functions and the dataset
```

## The equity library (`equitylib.compute`)

Frames are `wide`: one row per language, one column per model (or tokenizer). Every measure is "lower is more even".

| function | what it computes |
|---|---|
| `mean_gap(wide, scale, anchor)` | gap: mean over languages of max(reference minus the language, 0) / scale; the reference is the best language, or a fixed `anchor` (the analyses use French for FLORES, English for Global-MMLU) |
| `gap_by_language(wide)` | the per-language distances behind it |
| `cumulative_gap(wide, order, scale)` | the same gap on the first N languages (pass-rate gap when applied to pass rates) |
| `cumulative_mean(wide, order)` | mean score over the first N languages |
| `cumulative_stat(wide, order, fn)` | any statistic (for example `gini`) on the first N languages |
| `gini`, `max_min_ratio` | Gini coefficient (same formula as token-cost-equity) and max/min ratio |
| `language_order(langs, info, near)` | resource order from `cc_spk_rank`; with `near=True` also matches dialect tags, other scripts and macrolanguage members; unmatched languages go last, alphabetically |
| `two_way_anova(wide)`, `tukey_nonadditivity(wide)` | variance decomposition of a complete language x model table (one value per cell) |
| `pareto_frontier`, `spearman`, `distribution_summary`, `share_below` | helpers |

```python
from equitylib import io, compute as C
df = io.load("data/equity_dataset.csv.gz")
pass60 = io.full_models(io.wide(df, "flores", "pass_rate_60", "en-x"))
C.mean_gap(pass60)                                           # pass-rate gap per model
C.cumulative_gap(pass60, C.language_order(pass60.index, io.languages(df)).lang)
```

## The dataset file

One measurement per row; columns `source, direction, model, lang, src_lang, tgt_lang, metric, value, n, label, note`.

| source | rows describe |
|---|---|
| `flores` | per model and language, direction `en-x` (language = target), `x-en` (language = source) or `en-x-reroute` (the two re-routed models, scores only): `chrfpp`, `spbleu`, `fail_rate`, `flagged_rate`, `chrfpp_clean_subset`, `pass_rate_{30,40,50,60}` (share of first-sample sentences with sentence chrF++ above the threshold) |
| `gmmlu` | per model and language: `accuracy`, `acc_cs`, `acc_ca`, `unparseable_rate` |
| `cost` | per model and direction: `usd_total` (all attempts) and `usd_per_1k_translations` |
| `cost_lang` | billed cost per sentence by model and language and direction (`usd_per_sentence`, with retries, billed prompt / completion / reasoning tokens); aggregated from the run databases |
| `reference_match` | share of a model's outputs identical to the English reference (`exact_match_rate`, by Joshi class and `all`) |
| `tokens`, `tokenizer_map` | token counts per tokenizer and language; evaluated model to tokenizer (`exact` or `proxy`) |
| `bouquet` | per model and language pair: `chrfpp`, `metricx`, `glotlid_score`, `glotlid_x_metricx` |
| `sotm_pooled`, `sotm_class` | pooled X to en and en to X per language; per-model scores by Joshi class |
| `language`, `language_map` | rank, name, ISO code, Joshi class; Global-MMLU to FLORES codes |
| `model_alias`, `provenance` | evaluated model to Bouquet name; upstream revisions the data came from |

The full schema is in the docstring of `equitylib/build.py`.

## Compatibility with token-cost-equity

- **Same maths, tested.** `tests/test_upstream_compat.py` checks that `cumulative_stat(..., gini)` and `(..., max_min_ratio)` reproduce the repository's published `gini_flores200.csv` and `ratio_flores200.csv` (N = 2 to 203, English included, `cc_spk_rank` order). A committed sample runs always; with the raw data downloaded it runs on all 60 tokenizers (maximum difference 1e-15).
- **Same schema.** `results/long/gini_flores200.csv` and `ratio_flores200.csv` have the upstream columns (`model, N, gini` / `max_min_ratio`) and match its values; our other curves use the same shape (`model, N, avg_pass_pct`, `pass_gap`, ...), and per-language tables use `iso_script`.
- **English.** The token curves use all 203 languages with English first (as upstream; disable with `python run_all.py --exclude-english-tokens`). Comparisons with model performance use the 202 evaluated languages, since English is not a target in the English-to-X run; the token Gini over both sets is in `results/tables/tokenization_vs_performance.csv` (`token_gini` for the 202, `token_gini_203` for the 203 of the report's tokenizer table).
- **Model names.** `data/model_aliases.csv` maps each evaluated model to the tokenizer entry in token-cost-equity (`exact` = same model id, `proxy` = a related model) and to its Bouquet name. When token-cost-equity adds a tokenizer for a model, change its row to `exact` and rebuild.
- **Pinned upstream.** `equitylib/pins.py` pins the commit or revision of all three sources and the SHA-256 of every downloaded file, and the dataset records them (`provenance` rows). The fgeval dataset's own `SHA256SUMS` for `sotm-2026-12` is currently stale (it lists the old `resource_cliff.csv`), so verification uses the repo's pins and only warns about upstream's list.
- **Configuration** follows the same `.env` + `PROJECT_ROOT` convention.

## Analyses

| module | produces |
|---|---|
| `a01_chrf_gap` | gap on chrF++, gap vs cost, gap vs quality (both directions) |
| `a02_pass_at_1` | pass@1 distributions across languages, threshold sensitivity (both directions) |
| `a03_cumulative` | average pass% and pass-rate gap as languages are added; pass% vs pass-rate gap (both directions) |
| `a04_tokenization` | token Gini / max-min vs performance equity; cumulative token Gini and ratio (upstream schema) |
| `a05_gmmlu` | Global-MMLU accuracy by model and language, curve, link to translation |
| `a06_bouquet` | Bouquet by direction, metric agreement, cumulative pass% with a combined language order, cross-check against FLORES |
| `a08_interactions` | how mean performance, performance equity, cost and cost equity interact (four scatter plots per direction), and cost vs performance per language for one representative model and for every model |
| `a07_direction` | into vs out of English per model: mean chrF++ and pass-rate gap in both directions, pooled cumulative curves, gap by Joshi class |
| `a09_anova` | two-way ANOVA (language x model) of FLORES quality: share of variance due to language and model, F tests, bootstrap intervals over languages, Tukey non-additivity, robustness checks (pass@1, arcsine, without command-a-plus, without CJK, X to English) |
| `a10_equity_table` | performance equity by model for the report table: average pass@1 and pass-rate gap on the top 20 languages and on all 202, languages with no passing sentence, Global-MMLU English minus others |

## Figure style

Figures follow the [State of Multilinguality figure style guide](https://github.com/ms0017/clear_figure_style_guide), vendored as `equitylib/clear_style.py` (commit `eedb704`; that repository has no licence file, so check with its owner before redistributing). Grey is the default for every mark; six recurring models are coloured and labelled directly (the guide's four in `MODEL_COLOURS`, plus gpt-6-astra in the guide's yellow and muse-wonder in a purple added in `equitylib/plots.py`). Each figure has a headline (the finding, no model names) and a subtitle above it, lower-case axis labels with units, and is written as `.pdf`, `.svg`, `.png` (300 dpi) and `.csv` with the plotted numbers. The guide's font is Segoe UI; without it matplotlib falls back to Inter or DejaVu Sans and `clear_style` warns, so final report figures should be re-rendered on a machine that has it. Circle = English to X, triangle = X to English; hatched hollow marker = reproduces the English reference (see below).

## Definitions and caveats

- **Cost** (in `a08_interactions`) is the billed cost of the final attempt of each sentence, so it includes reasoning tokens; for models that reason a lot (about 90% of the output for `grok-4.7` and the Qwen models) per-language cost reflects reasoning length as much as tokenization. **Cost equity** is the Gini of the per-language cost (as in token-cost-equity); performance equity is the gap on chrF++. The representative model for the per-language figure is chosen to be strong, not to reproduce the references and to use almost no reasoning tokens (it is `gemini-4-carbon`); change it with `analyses.a08_interactions.run(df, out, model=...)`.

- **pass**: sentence-level chrF++ above **60** (the data is on a 0 to 100 scale; this is 0.6 on a 0 to 1 scale), first sample only. The threshold is one constant, `PASS_THRESHOLD` in `analyses/_common.py`; the dataset has pass rates at 30, 40, 50 and 60 and `a02_pass_at_1` reports how little the model ranking changes with it.
- **Language set**: the 202 evaluated target languages, in resource order. English is not a target in the English-to-X run, and `ajp_Arab` (South Levantine Arabic) is left out as in token-cost-equity (Table 5.3 of the report), because its ISO 639-3 code was deprecated and merged into `apc`.
- **Model set**: 15 models. `cohere/command-a-plus` is dropped when the dataset is loaded (`equitylib.io.EXCLUDED_MODELS`): although reasoning was disabled and no reasoning tokens are reported, it writes its reasoning into the answer in about 38% of FLORES outputs, so its scores and costs measure that format failure. Its tokenizer stays in the token counts.
- **Both directions are analysed** (English to X; X to English, files with an `_xen` suffix). `claude-fable-5.2` and `claude-opus-5.5` reproduce English FLORES references verbatim in their X to English output (28.9% and 7.7% of sentences, against 2.3% or less for the others), so their X to English scores reflect recall: they are marked with a hatched marker (and a dagger in labels) and left out of frontiers and pooled curves. A model is flagged when more than 5% of its outputs equal the reference.
- For the two models that changed provider between the runs (`deepseek-v4-pro-0813`, `gemini-4-argon`), the direction comparison uses the English-to-X re-run on the new provider, so both directions use the same provider.
- **Gap reference.** Every gap is anchored on a fixed language, French for FLORES (`ANCHOR`) and English for Global-MMLU (`GMMLU_ANCHOR`) in `analyses/_common.py`, so gaps are comparable across models, directions and language subsets. Per-language shortfalls are clipped at 0: a language above the anchor counts as 0 rather than offsetting others.
- **The gap and the pass-rate gap measure unevenness, not quality.** They use a reference language that every model scores near its ceiling in, so a model that is weak in the reference language too looks even, and on chrF++ they nearly mirror the average. Report them with the level.
- Five models use a related model's tokenizer as a stand-in (`proxy`); the exact-match subset is the safer comparison.
- FLORES has 100 sentences per language and Bouquet one, so single-language numbers are noisy.
- Cost counts all attempts including retries.
- `mistral-large-4-0` is excluded (it failed its pilot).

## Data terms

The Hugging Face dataset is gated and its files carry redistribution terms, so raw data is not in this repository. `data/equity_dataset.csv.gz` contains only aggregated scores (no benchmark text). Check the source licences before sharing it further.

## Tests

```bash
python -m pytest -q tests
```
