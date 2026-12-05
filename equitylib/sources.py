"""Registry of the raw data sources and the downloader (no analysis code here).

Sources
-------
1. Hugging Face dataset ``African-Languages-Lab/fgeval-main-2026-11`` (GATED: request access on the dataset
   page, then export ``HF_TOKEN=<your read token>``). Used files:
     main-2026-11/derived/scores/mt_by_direction.csv   per model x language FLORES en->X scores
     main-2026-11/derived/scores/mc_by_language.csv    per model x language Global-MMLU Lite scores
     main-2026-11/derived/output_features.parquet      per sentence chrF++ (for pass@1) and Joshi classes
     main-2026-11/results/tables/cost_quality_flores.csv  spend per model for the FLORES run
     sotm-2026-12/results/figures/direction_languages.csv pooled X->en and en->X per language
     sotm-2026-12/results/figures/resource_cliff.csv      per model x Joshi class scores (both directions)
2. Hugging Face Space ``facebook/bouquet``: ``data/mt_benchmark_micro/<model>/scores.csv`` (public).
3. GitHub ``clear-coalition-ai/token-cost-equity``: FLORES token counts per tokenizer and language, and the
   language ranking ``cc_spk_rank`` (public).

Files are stored under ``data/raw/`` (git-ignored). Hugging Face files are checked against the dataset's
``SHA256SUMS`` when listed there.
"""
from __future__ import annotations

import hashlib
import os
import re
import subprocess
import shutil
from dataclasses import dataclass
from pathlib import Path

import requests

HF_DATASET = "African-Languages-Lab/fgeval-main-2026-11"
HF_BASE = f"https://huggingface.co/datasets/{HF_DATASET}/resolve/main"
BOUQUET_API = "https://huggingface.co/api/spaces/facebook/bouquet/tree/main/data/mt_benchmark_micro"
BOUQUET_BASE = "https://huggingface.co/spaces/facebook/bouquet/resolve/main/data/mt_benchmark_micro"
GITHUB_REPO = "clear-coalition-ai/token-cost-equity"
GITHUB_RAW = f"https://raw.githubusercontent.com/{GITHUB_REPO}/main"
TOKEN_FILE = "02_output_model_experiments/flores200_token_counts_langinfo.csv"


@dataclass(frozen=True)
class Source:
    url: str
    dest: str               # relative to the raw directory
    gated: bool = False     # needs HF_TOKEN
    sums: str | None = None  # which SHA256SUMS file lists it: "main" or "sotm"
    sums_key: str | None = None


HF_FILES = [
    Source(f"{HF_BASE}/main-2026-11/derived/scores/mt_by_direction.csv", "hf/mt_by_direction.csv", True, "main", "derived/scores/mt_by_direction.csv"),
    Source(f"{HF_BASE}/main-2026-11/derived/scores/mc_by_language.csv", "hf/mc_by_language.csv", True, "main", "derived/scores/mc_by_language.csv"),
    Source(f"{HF_BASE}/main-2026-11/derived/output_features.parquet", "hf/output_features.parquet", True, "main", "derived/output_features.parquet"),
    Source(f"{HF_BASE}/main-2026-11/results/tables/cost_quality_flores.csv", "hf/cost_quality_flores.csv", True, "main", "results/tables/cost_quality_flores.csv"),
    Source(f"{HF_BASE}/sotm-2026-12/results/figures/direction_languages.csv", "hf/direction_languages.csv", True, "sotm", "results/figures/direction_languages.csv"),
    Source(f"{HF_BASE}/sotm-2026-12/results/figures/resource_cliff.csv", "hf/resource_cliff.csv", True, "sotm", "results/figures/resource_cliff.csv"),
]
SUMS = {"main": f"{HF_BASE}/main-2026-11/SHA256SUMS", "sotm": f"{HF_BASE}/sotm-2026-12/SHA256SUMS"}


def _headers(gated: bool, token: str | None) -> dict:
    return {"Authorization": f"Bearer {token}"} if gated and token else {}


def _get(url: str, dest: Path, gated: bool = False, token: str | None = None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, headers=_headers(gated, token), stream=True, timeout=120, allow_redirects=True) as r:
        if r.status_code in (401, 403):
            raise PermissionError(
                f"{r.status_code} from {url}\n"
                "The Hugging Face dataset is gated. Request access on the dataset page, wait for approval, then run\n"
                "  export HF_TOKEN=<a read token from https://huggingface.co/settings/tokens>")
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    tmp.replace(dest)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_sums(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        m = re.match(r"^([0-9a-f]{64})\s+\*?(\S.*)$", line.strip())
        if m:
            out[m.group(2).strip()] = m.group(1)
    return out


def fetch_hf_sums(raw: Path, token: str | None) -> dict:
    sums = {}
    for key, url in SUMS.items():
        p = raw / "hf" / f"SHA256SUMS.{key}"
        _get(url, p, True, token)
        sums[key] = _parse_sums(p.read_text())
    return sums


def bouquet_models() -> list[str]:
    r = requests.get(BOUQUET_API, timeout=60)
    r.raise_for_status()
    return sorted(Path(x["path"]).name for x in r.json() if x["type"] == "directory")


def _fetch_github_file(rel: str, dest: Path) -> None:
    """Raw download; fall back to a shallow git clone if raw.githubusercontent.com is unreachable."""
    try:
        _get(f"{GITHUB_RAW}/{rel}", dest)
        return
    except Exception as e:  # noqa: BLE001
        print(f"  raw download failed ({e}); trying git clone")
    tmp = dest.parent / "_clone"
    shutil.rmtree(tmp, ignore_errors=True)
    subprocess.run(["git", "clone", "--depth", "1", f"https://github.com/{GITHUB_REPO}", str(tmp)], check=True)
    shutil.copy(tmp / rel, dest)
    shutil.rmtree(tmp, ignore_errors=True)


def download_all(raw_dir: str | Path = "data/raw", token: str | None = None, force: bool = False) -> Path:
    """Download every raw source into ``raw_dir``. Existing files that verify are kept unless ``force``."""
    raw = Path(raw_dir)
    token = token or os.environ.get("HF_TOKEN")
    if not token:
        print("HF_TOKEN is not set: the gated fgeval files will fail unless they are already in", raw)

    # 1. fgeval dataset (gated)
    sums = fetch_hf_sums(raw, token) if token else {}
    for s in HF_FILES:
        dest = raw / s.dest
        want = sums.get(s.sums, {}).get(s.sums_key) if s.sums else None
        if dest.exists() and not force and (want is None or _sha256(dest) == want):
            print(f"  have {s.dest}")
            continue
        print(f"  downloading {s.dest}")
        _get(s.url, dest, s.gated, token)
        if want and _sha256(dest) != want:
            raise RuntimeError(f"checksum mismatch for {s.dest}")

    # 2. Bouquet space (public)
    for m in bouquet_models():
        dest = raw / "bouquet" / m / "scores.csv"
        if dest.exists() and not force:
            continue
        print(f"  downloading bouquet/{m}")
        _get(f"{BOUQUET_BASE}/{m}/scores.csv", dest)

    # 3. token-cost-equity (public)
    dest = raw / "github" / "flores200_token_counts_langinfo.csv"
    if not dest.exists() or force:
        print("  downloading token-cost-equity token counts")
        _fetch_github_file(TOKEN_FILE, dest)
    return raw
