#!/usr/bin/env python3
"""Download every raw data source into data/raw (git-ignored) at the revisions pinned in equitylib/pins.py.

    HF_TOKEN=<Hugging Face read token>    # in the environment or in .env; the fgeval dataset is gated
    python scripts/download_data.py [--force] [--latest] [--raw data/raw]

Public sources (Bouquet, token-cost-equity) need no token. Files already present and verifying against the dataset's
SHA256SUMS are skipped unless --force. --latest resolves and downloads the newest upstream revisions instead of the
pinned ones and prints the lines to paste into equitylib/pins.py.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from equitylib.config import project_root  # noqa: E402
from equitylib.sources import download_all  # noqa: E402


def main(argv=None):
    root = project_root()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default=str(root / "data" / "raw"), help="where to store the raw files")
    ap.add_argument("--force", action="store_true", help="re-download files that already exist")
    ap.add_argument("--latest", action="store_true", help="use the newest upstream revisions instead of the pinned ones")
    ap.add_argument("--skip-stores", action="store_true",
                    help="do not download the run databases (about 0.7 GB) that cost per language is aggregated from; "
                         "the dataset can then only be rebuilt if data/raw/hf/cost_by_language_*.csv already exist")
    a = ap.parse_args(argv)
    raw = download_all(a.raw, force=a.force, latest=a.latest, stores=not a.skip_stores)
    print("raw data in", raw)


if __name__ == "__main__":
    main()
