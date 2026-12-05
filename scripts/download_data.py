#!/usr/bin/env python3
"""Download every raw data source into data/raw (git-ignored).

    export HF_TOKEN=<Hugging Face read token>      # the fgeval dataset is gated: request access first
    python scripts/download_data.py [--force] [--raw data/raw]

Public sources (Bouquet, token-cost-equity) need no token. Files that are already present and verify against the
dataset's SHA256SUMS are skipped unless --force is given.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from equitylib.sources import download_all  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default="data/raw", help="where to store the raw files (default data/raw)")
    ap.add_argument("--force", action="store_true", help="re-download files that already exist")
    a = ap.parse_args(argv)
    raw = download_all(a.raw, force=a.force)
    print("raw data in", raw)


if __name__ == "__main__":
    main()
