#!/usr/bin/env python3
"""Consolidate the raw sources into the single analysis file data/equity_dataset.csv.gz.

    python scripts/build_dataset.py [--raw data/raw] [--out data/equity_dataset.csv.gz]

See equitylib/build.py for the schema. The output is deterministic, so rebuilding from the same raw files
produces an identical file.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from equitylib import build as B  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default=str(B.DATASET_PATH))
    a = ap.parse_args(argv)
    df = B.build(a.raw)
    path = B.write(df, a.out)
    print(f"wrote {path} ({path.stat().st_size / 1e6:.2f} MB, {len(df):,} rows)")
    print(df.groupby("source").size().to_string())


if __name__ == "__main__":
    main()
