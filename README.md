# equity

Language-equity analysis of multilingual model evaluations: how evenly do models perform across languages, what does evenness cost, and does it relate to how many tokens a language needs?

It combines four sources into **one file** and regenerates every table and figure from it:

| source | what | access |
|---|---|---|
| [`African-Languages-Lab/fgeval-main-2026-11`](https://huggingface.co/datasets/African-Languages-Lab/fgeval-main-2026-11) | FLORES-200 English to X (16 models, 203 languages) and Global-MMLU Lite (23 languages), plus pooled X to en results from `sotm-2026-12` | gated: request access, then set `HF_TOKEN` |
| [`facebook/bouquet`](https://huggingface.co/spaces/facebook/bouquet) `mt_benchmark_micro` | 10 models, 1,062 language pairs each (one sentence per pair) | public |
| [`clear-coalition-ai/token-cost-equity`](https://github.com/clear-coalition-ai/token-cost-equity) | tokens per language and tokenizer, and the language ranking `cc_spk_rank` | public |

## Quick start

```bash
pip install -r requirements.txt
python run_all.py            # regenerates everything in results/ from the cached data/equity_dataset.csv.gz
```

`data/equity_dataset.csv.gz` (0.6 MB) is committed, so nothing needs downloading to reproduce the figures.

```bash
export HF_TOKEN=<Hugging Face read token>      # only needed to rebuild the dataset file
python run_all.py --refresh                    # rebuild data/equity_dataset.csv.gz from the raw data, then regenerate
python run_all.py --refresh --redownload       # also re-download the raw data first
python run_all.py --only a03_cumulative        # run one analysis
```

`run_all.py` recreates the dataset file by itself if it is missing. To run the steps separately:

```bash
python scripts/download_data.py        # raw data -> data/raw/ (checksum-verified against the dataset's SHA256SUMS)
python scripts/build_dataset.py        # data/raw -> data/equity_dataset.csv.gz (deterministic: same input, same bytes)
python run_all.py                      # data/equity_dataset.csv.gz -> results/
```

Walk through the analysis step by step, with a report at the end: [`notebooks/equity_walkthrough.ipynb`](notebooks/equity_walkthrough.ipynb) (already executed, so it renders on GitHub).

## Layout

```
data/equity_dataset.csv.gz   the single consolidated file (tidy long table), cached in the repo
data/raw/                    raw downloads (git-ignored)
equitylib/                   the library
  compute.py                 ALL equity measures (pandas only; no I/O, no plotting)
  io.py                      load the dataset and slice it into wide frames
  build.py                   munging: raw sources -> the single file
  sources.py                 source registry and downloader
  plots.py                   shared matplotlib helpers
analyses/                    one module per analysis, all built on equitylib (each can be run on its own)
scripts/                     download_data.py, build_dataset.py
run_all.py                   regenerate all figures and tables
notebooks/                   step-by-step walkthrough and report
results/figures, results/tables   outputs (PNG and CSV)
tests/                       pytest for the equity functions and the dataset
```

## The equity library (`equitylib.compute`)

Frames are `wide`: one row per language, one column per model (or tokenizer). Every measure is "lower is more even".

| function | what it computes |
|---|---|
| `gap_auc(wide, scale)` | 1-AUC: mean over languages of (best language minus the language) / scale |
| `gap_by_language(wide)` | the per-language distances behind it |
| `cumulative_gap(wide, order, scale)` | the same gap on the first N languages (1-AUC2 when applied to pass rates) |
| `cumulative_mean(wide, order)` | mean score over the first N languages |
| `cumulative_stat(wide, order, fn)` | any statistic (for example `gini`) on the first N languages |
| `gini`, `max_min_ratio` | Gini coefficient (same formula as token-cost-equity) and max/min ratio |
| `language_order(langs, info, near)` | resource order from `cc_spk_rank`; with `near=True` also matches dialect tags, other scripts and macrolanguage members; unmatched languages go last, alphabetically |
| `pareto_frontier`, `spearman`, `distribution_summary`, `share_below` | helpers |

```python
from equitylib import io, compute as C
df = io.load("data/equity_dataset.csv.gz")
pass50 = io.full_models(io.wide(df, "flores", "pass_rate_50", "en-x"))
C.gap_auc(pass50)                                           # 1-AUC2 per model
C.cumulative_gap(pass50, C.language_order(pass50.index, io.languages(df)).lang)
```

## The dataset file

One measurement per row; columns `source, direction, model, lang, src_lang, tgt_lang, metric, value, n, label, note`.

| source | rows describe |
|---|---|
| `flores` | per model and target language (direction `en-x`): `chrfpp`, `spbleu`, `fail_rate`, `flagged_rate`, `chrfpp_clean_subset`, `pass_rate_{30,40,50,60}` (share of first-sample sentences with sentence chrF++ above the threshold) |
| `gmmlu` | per model and language: `accuracy`, `acc_cs`, `acc_ca`, `unparseable_rate` |
| `cost` | per model: `usd_total` (all attempts) and `usd_per_1k_translations` |
| `tokens`, `tokenizer_map` | token counts per tokenizer and language; evaluated model to tokenizer (`exact` or `proxy`) |
| `bouquet` | per model and language pair: `chrfpp`, `metricx`, `glotlid_score`, `glotlid_x_metricx` |
| `sotm_pooled`, `sotm_class` | pooled X to en and en to X per language; per-model scores by Joshi class |
| `language`, `language_map` | rank, name, ISO code, Joshi class; Global-MMLU to FLORES codes |

The full schema is in the docstring of `equitylib/build.py`.

## Analyses

| module | produces |
|---|---|
| `a01_chrf_gap` | 1-AUC on chrF++, gap vs cost, gap vs quality |
| `a02_pass_at_1` | pass@1 distributions across languages, threshold sensitivity |
| `a03_cumulative` | average pass% and 1-AUC2 as languages are added; pass% vs 1-AUC2 |
| `a04_tokenization` | token Gini / max-min vs performance equity; cumulative token Gini |
| `a05_gmmlu` | Global-MMLU accuracy by model and language, curve, link to translation |
| `a06_bouquet` | Bouquet by direction, metric agreement, cumulative pass% with a combined language order, cross-check against FLORES |
| `a07_direction` | pooled into vs out of English, class-level 1-AUC |

## Definitions and caveats

- **pass**: sentence-level chrF++ above 50 (the data is on a 0 to 100 scale; this is 0.5 on a 0 to 1 scale), first sample only.
- **Language set**: the 202 evaluated target languages that have a resource rank. English is not a target in the English-to-X run, and `ajp_Arab` has no rank in token-cost-equity.
- **All model-level results are English to X.** The X to en run (`x2en-2026-12`) is not published per model and language yet; `a07_direction` uses only pooled and class-level numbers.
- **1-AUC and 1-AUC2 measure unevenness, not quality.** They use each model's own best language as the reference, so a model with a weak best language looks even, and they nearly mirror the average when the best language is near a ceiling. Report them with the level.
- `claude-fable-5.2` and `claude-opus-5.5` reproduce English FLORES references verbatim in X to en output, so their X to en scores largely reflect recall.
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
