"""One module per analysis. Each exposes ``run(df, out_dir) -> dict`` and can also be run on its own:

    python -m analyses.a03_cumulative [--data data/equity_dataset.csv.gz] [--out results]
"""
ALL = ["a01_chrf_gap", "a02_pass_at_1", "a03_cumulative", "a04_tokenization", "a05_gmmlu", "a06_bouquet", "a07_direction", "a08_interactions", "a09_anova", "a10_equity_table", "a11_pareto"]
