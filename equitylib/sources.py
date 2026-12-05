"""Registry of the raw data sources and the downloader (no analysis code here).

Sources (each pinned to a fixed revision in :mod:`equitylib.pins`)
------------------------------------------------------------------
1. Hugging Face dataset ``African-Languages-Lab/fgeval-main-2026-11`` (GATED: request access on the dataset
   page, then set ``HF_TOKEN``). Used files:
     main-2026-11/derived/scores/mt_by_direction.csv   per model x language FLORES en->X scores
     main-2026-11/derived/scores/mc_by_language.csv    per model x language Global-MMLU Lite scores
     main-2026-11/derived/output_features.parquet      per sentence chrF++ (for pass@1) and Joshi classes
     main-2026-11/results/tables/cost_quality_flores.csv  spend per model for the FLORES run
     sotm-2026-12/results/figures/direction_languages.csv pooled X->en and en->X per language
     sotm-2026-12/results/figures/resource_cliff.csv      per model x Joshi class scores (both directions)
     x2en-2026-12/derived/...                          the FLORES X->English run (16 models): scores, per-sentence
                                                       chrF++, cost, and how often models reproduce the references
     en2x-reroute-2026-12/derived/scores/mt_by_direction.csv  English->X re-run of the two re-routed models
2. Hugging Face Space ``facebook/bouquet``: ``data/mt_benchmark_micro/<model>/scores.csv`` (public).
3. GitHub ``clear-coalition-ai/token-cost-equity``: FLORES token counts per tokenizer and language (with the
   language ranking ``cc_spk_rank``), plus its published ``gini_flores200.csv`` and ``ratio_flores200.csv``, which
   the tests use to check that this library reproduces them (public).

Files go under ``data/raw/`` (git-ignored). Hugging Face files are checked against the dataset's ``SHA256SUMS``
when listed there, and ``data/raw/PROVENANCE.json`` records the revisions that were downloaded.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import requests

from . import pins
from .config import load_env

HF_DATASET = "African-Languages-Lab/fgeval-main-2026-11"
BOUQUET_SPACE = "facebook/bouquet"
GITHUB_REPO = "clear-coalition-ai/token-cost-equity"
TOKEN_FILE = "02_output_model_experiments/flores200_token_counts_langinfo.csv"
GINI_FILE = "03_output_analysis/gini_flores200.csv"
RATIO_FILE = "03_output_analysis/ratio_flores200.csv"


@dataclass(frozen=True)
class Source:
    url: str
    dest: str               # relative to the raw directory
    gated: bool = False     # needs HF_TOKEN
    sums: str | None = None  # which SHA256SUMS file lists it: "main" or "sotm"
    sums_key: str | None = None


def _hf_base(rev: str) -> str:
    return f"https://huggingface.co/datasets/{HF_DATASET}/resolve/{rev}"


def hf_files(rev: str) -> list[Source]:
    b = _hf_base(rev)
    return [
        Source(f"{b}/main-2026-11/derived/scores/mt_by_direction.csv", "hf/mt_by_direction.csv", True, "main", "derived/scores/mt_by_direction.csv"),
        Source(f"{b}/main-2026-11/derived/scores/mc_by_language.csv", "hf/mc_by_language.csv", True, "main", "derived/scores/mc_by_language.csv"),
        Source(f"{b}/main-2026-11/derived/output_features.parquet", "hf/output_features.parquet", True, "main", "derived/output_features.parquet"),
        Source(f"{b}/main-2026-11/results/tables/cost_quality_flores.csv", "hf/cost_quality_flores.csv", True, "main", "results/tables/cost_quality_flores.csv"),
        Source(f"{b}/sotm-2026-12/results/figures/direction_languages.csv", "hf/direction_languages.csv", True, "sotm", "results/figures/direction_languages.csv"),
        Source(f"{b}/sotm-2026-12/results/figures/resource_cliff.csv", "hf/resource_cliff.csv", True, "sotm", "results/figures/resource_cliff.csv"),
        # X -> English run (16 models, 203 languages -> English)
        Source(f"{b}/x2en-2026-12/derived/scores/mt_by_direction.csv", "hf/x2en_mt_by_direction.csv", True, "x2en", "derived/scores/mt_by_direction.csv"),
        Source(f"{b}/x2en-2026-12/derived/output_features.parquet", "hf/x2en_output_features.parquet", True, "x2en", "derived/output_features.parquet"),
        Source(f"{b}/x2en-2026-12/results/tables/cost_quality_flores.csv", "hf/x2en_cost_quality_flores.csv", True, "x2en", "results/tables/cost_quality_flores.csv"),
        Source(f"{b}/x2en-2026-12/results/directions/reference_exact_match_x2en.csv", "hf/x2en_reference_exact_match.csv", True, "x2en", "results/directions/reference_exact_match_x2en.csv"),
        Source(f"{b}/x2en-2026-12/results/directions/reference_exact_match_main.csv", "hf/main_reference_exact_match.csv", True, "x2en", "results/directions/reference_exact_match_main.csv"),
        # English -> X re-run of the two models that changed provider for the X -> English run
        Source(f"{b}/en2x-reroute-2026-12/derived/scores/mt_by_direction.csv", "hf/en2x_reroute_mt_by_direction.csv", True, "reroute", "derived/scores/mt_by_direction.csv"),
    ]


def store_files(rev: str) -> list[Source]:
    """The run databases (large): used once to aggregate cost per language (see :mod:`equitylib.storeagg`)."""
    b = _hf_base(rev)
    return [
        Source(f"{b}/main-2026-11/store/store.sqlite.zst", "hf/store_main.sqlite.zst", True, "main", "store/store.sqlite.zst"),
        Source(f"{b}/x2en-2026-12/store/store.sqlite.zst", "hf/store_x2en.sqlite.zst", True, "x2en", "store/store.sqlite.zst"),
    ]


# raw database -> aggregated cost table (written next to it)
COST_TABLES = {"hf/store_main.sqlite.zst": "hf/cost_by_language_enx.csv", "hf/store_x2en.sqlite.zst": "hf/cost_by_language_xen.csv"}


def sums_urls(rev: str) -> dict[str, str]:
    b = _hf_base(rev)
    return {"main": f"{b}/main-2026-11/SHA256SUMS", "sotm": f"{b}/sotm-2026-12/SHA256SUMS",
            "x2en": f"{b}/x2en-2026-12/SHA256SUMS", "reroute": f"{b}/en2x-reroute-2026-12/SHA256SUMS"}


def _headers(gated: bool, token: str | None) -> dict:
    return {"Authorization": f"Bearer {token}"} if gated and token else {}


def _get(url: str, dest: Path, gated: bool = False, token: str | None = None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, headers=_headers(gated, token), stream=True, timeout=120, allow_redirects=True) as r:
        if r.status_code in (401, 403):
            raise PermissionError(
                f"{r.status_code} from {url}\n"
                "The Hugging Face dataset is gated. Request access on the dataset page, wait for approval, then set\n"
                "  HF_TOKEN=<a read token from https://huggingface.co/settings/tokens>   (environment variable or .env)")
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


def resolve_latest(token: str | None = None) -> dict:
    """Current revisions of the three upstream sources (network calls; GitHub falls back to ``main``)."""
    out = {}
    r = requests.get(f"https://huggingface.co/api/datasets/{HF_DATASET}", headers=_headers(True, token), timeout=60)
    r.raise_for_status()
    out["FGEVAL_REV"] = r.json()["sha"]
    r = requests.get(f"https://huggingface.co/api/spaces/{BOUQUET_SPACE}", timeout=60)
    r.raise_for_status()
    out["BOUQUET_REV"] = r.json()["sha"]
    try:
        r = requests.get(f"https://api.github.com/repos/{GITHUB_REPO}/commits/main", timeout=60)
        r.raise_for_status()
        out["TOKEN_COST_EQUITY_REV"] = r.json()["sha"]
    except Exception:  # noqa: BLE001  (API blocked or rate limited: ask git instead)
        try:
            res = subprocess.run(["git", "ls-remote", f"https://github.com/{GITHUB_REPO}", "HEAD"], capture_output=True, text=True, check=True)
            out["TOKEN_COST_EQUITY_REV"] = res.stdout.split()[0]
        except Exception:  # noqa: BLE001
            out["TOKEN_COST_EQUITY_REV"] = "main"
    return out


def bouquet_models(rev: str) -> list[str]:
    r = requests.get(f"https://huggingface.co/api/spaces/{BOUQUET_SPACE}/tree/{rev}/data/mt_benchmark_micro", timeout=60)
    r.raise_for_status()
    return sorted(Path(x["path"]).name for x in r.json() if x["type"] == "directory")


def _fetch_github_file(rel: str, dest: Path, rev: str) -> None:
    """Raw download at the pinned commit; fall back to a git clone if raw.githubusercontent.com is unreachable."""
    try:
        _get(f"https://raw.githubusercontent.com/{GITHUB_REPO}/{rev}/{rel}", dest)
        return
    except Exception as e:  # noqa: BLE001
        print(f"  raw download failed ({e}); trying git clone")
    tmp = dest.parent / "_clone"
    shutil.rmtree(tmp, ignore_errors=True)
    subprocess.run(["git", "clone", f"https://github.com/{GITHUB_REPO}", str(tmp)], check=True)
    subprocess.run(["git", "-C", str(tmp), "checkout", "-q", rev], check=True)
    shutil.copy(tmp / rel, dest)
    shutil.rmtree(tmp, ignore_errors=True)


def _verify_pins(raw: Path, latest: bool) -> None:
    """Check every pinned file hash; in ``latest`` mode print the hashes to paste into pins.SHA256."""
    files = sorted(p for p in raw.rglob("*") if p.is_file() and p.suffix in (".csv", ".parquet", ".zst")
                   and "SHA256SUMS" not in p.name and not p.name.startswith("cost_by_language"))
    got = {str(p.relative_to(raw)): _sha256(p) for p in files}
    if latest:
        print("\nSHA256 of the downloaded files (paste into equitylib/pins.py):")
        print("SHA256 = {")
        for k, v in got.items():
            print(f'    "{k}": "{v}",')
        print("}")
        return
    bad = [k for k, v in pins.SHA256.items() if k in got and got[k] != v]
    if bad:
        raise RuntimeError(f"files differ from the pinned hashes: {bad}")


def download_all(raw_dir: str | Path = "data/raw", token: str | None = None, force: bool = False, latest: bool = False,
                 stores: bool = True) -> Path:
    """Download every raw source into ``raw_dir`` at the pinned revisions (or the latest with ``latest=True``).

    Existing files that verify are kept unless ``force``. Writes ``PROVENANCE.json`` with the revisions used.
    """
    raw = Path(raw_dir)
    load_env()
    token = token or os.environ.get("HF_TOKEN")
    revs = {"FGEVAL_REV": pins.FGEVAL_REV, "BOUQUET_REV": pins.BOUQUET_REV, "TOKEN_COST_EQUITY_REV": pins.TOKEN_COST_EQUITY_REV}
    if latest:
        revs = resolve_latest(token)
        force = True
        print("latest revisions (paste into equitylib/pins.py once you are happy with the data):")
        for k, v in revs.items():
            print(f'  {k} = "{v}"')
    if not token:
        print("HF_TOKEN is not set: the gated fgeval files will fail unless they are already in", raw)

    # 1. fgeval dataset (gated)
    sums = {}
    if token:
        for key, url in sums_urls(revs["FGEVAL_REV"]).items():
            p = raw / "hf" / f"SHA256SUMS.{key}"
            _get(url, p, True, token)
            sums[key] = _parse_sums(p.read_text())
    for s in hf_files(revs["FGEVAL_REV"]) + (store_files(revs["FGEVAL_REV"]) if stores else []):
        dest = raw / s.dest
        up = sums.get(s.sums, {}).get(s.sums_key) if s.sums else None        # upstream's own list
        pin = None if latest else pins.SHA256.get(s.dest)                    # this repo's pinned hash
        want = pin                                                           # only our own pins are fatal
        if dest.exists() and not force and (want is None or _sha256(dest) == want):
            print(f"  have {s.dest}")
            continue
        print(f"  downloading {s.dest}")
        _get(s.url, dest, s.gated, token)
        got = _sha256(dest)
        if want and got != want and not latest:
            raise RuntimeError(f"checksum mismatch for {s.dest}: got {got[:12]}, expected {want[:12]}")
        if up and got != up:
            print(f"  note: upstream SHA256SUMS lists a different hash for {s.dest} (its list may be stale); "
                  f"keeping the file as served at the pinned revision")

    # 2. Bouquet space (public)
    base = f"https://huggingface.co/spaces/{BOUQUET_SPACE}/resolve/{revs['BOUQUET_REV']}/data/mt_benchmark_micro"
    for m in bouquet_models(revs["BOUQUET_REV"]):
        dest = raw / "bouquet" / m / "scores.csv"
        if dest.exists() and not force:
            continue
        print(f"  downloading bouquet/{m}")
        _get(f"{base}/{m}/scores.csv", dest)

    # 3. token-cost-equity (public): token counts and the published tables used as a reference in the tests
    for rel, name in ((TOKEN_FILE, "flores200_token_counts_langinfo.csv"), (GINI_FILE, "gini_flores200.csv"), (RATIO_FILE, "ratio_flores200.csv")):
        dest = raw / "github" / name
        if not dest.exists() or force:
            print(f"  downloading token-cost-equity {name}")
            _fetch_github_file(rel, dest, revs["TOKEN_COST_EQUITY_REV"])

    if stores:
        from .storeagg import aggregate
        for zst, csv in COST_TABLES.items():
            if (raw / zst).exists() and (force or not (raw / csv).exists()):
                print(f"  aggregating cost per language from {zst}")
                aggregate(raw / zst, raw / csv)
    _verify_pins(raw, latest)
    prov = {
        "fgeval_dataset": {"repo": HF_DATASET, "revision": revs["FGEVAL_REV"], "url": f"https://huggingface.co/datasets/{HF_DATASET}"},
        "bouquet_space": {"repo": BOUQUET_SPACE, "revision": revs["BOUQUET_REV"], "url": f"https://huggingface.co/spaces/{BOUQUET_SPACE}"},
        "token_cost_equity": {"repo": GITHUB_REPO, "revision": revs["TOKEN_COST_EQUITY_REV"], "url": f"https://github.com/{GITHUB_REPO}"},
    }
    (raw / "PROVENANCE.json").write_text(json.dumps(prov, indent=2) + "\n")
    return raw
