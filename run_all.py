#!/usr/bin/env python3
"""Regenerate every table and figure from the single consolidated file.

    python run_all.py                 # use data/equity_dataset.csv.gz if it exists (cached in the repo)
    python run_all.py --refresh       # rebuild the file from the raw data (downloads it first if missing)
    python run_all.py --refresh --redownload     # also re-download the raw data
    python run_all.py --only a03_cumulative a06_bouquet

If the dataset file does not exist it is rebuilt automatically. Rebuilding needs the gated Hugging Face dataset:
request access, then ``export HF_TOKEN=<read token>``. Outputs go to results/figures and results/tables.
"""
import argparse
import importlib
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from analyses import ALL  # noqa: E402
from equitylib import build as B, io  # noqa: E402
from equitylib.sources import download_all  # noqa: E402


def ensure_dataset(path: Path, raw: Path, refresh: bool, redownload: bool) -> Path:
    if path.exists() and not refresh:
        print(f"using cached {path}")
        return path
    print("building the consolidated dataset" + (" (forced refresh)" if refresh else f" ({path} not found)"))
    needed = [raw / "hf" / "output_features.parquet", raw / "github" / "flores200_token_counts_langinfo.csv"]
    if redownload or not all(p.exists() for p in needed):
        download_all(raw, force=redownload)
    df = B.build(raw)
    B.write(df, path)
    print(f"wrote {path} ({path.stat().st_size / 1e6:.2f} MB, {len(df):,} rows)")
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / B.DATASET_PATH), help="consolidated dataset file")
    ap.add_argument("--raw", default=str(ROOT / "data" / "raw"), help="raw data directory (used when rebuilding)")
    ap.add_argument("--out", default=str(ROOT / "results"), help="output directory")
    ap.add_argument("--refresh", action="store_true", help="rebuild the dataset file even if it exists")
    ap.add_argument("--redownload", action="store_true", help="with --refresh (or a missing file): re-download the raw data")
    ap.add_argument("--only", nargs="*", choices=ALL, help="run only these analyses")
    a = ap.parse_args(argv)

    data = ensure_dataset(Path(a.data), Path(a.raw), a.refresh, a.redownload)
    df = io.load(data)
    out = Path(a.out)
    failures = []
    for name in (a.only or ALL):
        t0 = time.time()
        try:
            res = importlib.import_module(f"analyses.{name}").run(df, out)
            print(f"[ok] {name} ({time.time() - t0:.1f}s): {res}")
        except Exception as e:  # noqa: BLE001  keep going so one broken analysis does not hide the rest
            failures.append(name)
            print(f"[FAILED] {name}: {type(e).__name__}: {e}")
    print(f"\nresults in {out}/figures and {out}/tables")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
