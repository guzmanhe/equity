Sample of three tokenizers (`openai/gpt-oss-20b`, `claude-fable-5`, `facebook/nllb-200-3.3B`) taken from
[clear-coalition-ai/token-cost-equity](https://github.com/clear-coalition-ai/token-cost-equity) at commit
`71c562921697c471dd4de56d71554c1f671815ff`:

- `upstream_token_counts_sample.csv`: `02_output_model_experiments/flores200_token_counts_langinfo.csv` (columns kept: model, iso_script, token_count, cc_spk_rank)
- `upstream_gini_sample.csv`, `upstream_ratio_sample.csv`: `03_output_analysis/gini_flores200.csv` and `ratio_flores200.csv`

`tests/test_upstream_compat.py` checks that `equitylib.compute` reproduces the published tables from these counts.
