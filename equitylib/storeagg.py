"""Aggregate the raw run databases (``store.sqlite``) into a small per-(model, language) cost table.

The databases are large (hundreds of MB compressed, GBs decompressed), so they are read once: the compressed file is
streamed into a temporary SQLite file, aggregated, and the temporary file is deleted. Only the aggregate is kept.

Per (model, language) over the scored FLORES requests of the full phase:
  n_requests              answered requests (about 100 sentences per language)
  n_cost_known            of those, how many reported a cost
  cost_final_usd          summed billed cost of the final (delivered) attempt of each request
  cost_all_attempts_usd   billed cost of every attempt, retries included
  prompt_tokens, completion_tokens, reasoning_tokens   billed tokens of the final attempts (reasoning tokens are reported
                          separately and for some providers exceed completion_tokens, so they are not always part of it)
"""
from __future__ import annotations

import sqlite3
import tempfile
from pathlib import Path

import pandas as pd

FINAL_SQL = """
select r.model_id as model, i.lang as lang, count(*) as n_requests,
       sum(case when a.cost_usd is not null then 1 else 0 end) as n_cost_known,
       sum(a.cost_usd) as cost_final_usd,
       sum(a.prompt_tokens) as prompt_tokens, sum(a.completion_tokens) as completion_tokens,
       sum(a.reasoning_tokens) as reasoning_tokens
from requests r
join attempts a on a.attempt_id = r.final_attempt_id
join items i on i.item_key = r.item_key
where r.phase = 'full' and r.task = 'flores' and r.superseded = 0 and r.status = 'done'
group by 1, 2
"""
ALL_SQL = """
select r.model_id as model, i.lang as lang, sum(a.cost_usd) as cost_all_attempts_usd, count(*) as n_attempts
from requests r
join attempts a on a.request_key = r.request_key
join items i on i.item_key = r.item_key
where r.phase = 'full' and r.task = 'flores' and r.superseded = 0 and r.status = 'done'
group by 1, 2
"""


def decompress(zst: Path, dest: Path) -> None:
    import zstandard
    dctx = zstandard.ZstdDecompressor(max_window_size=2 ** 31)
    with open(zst, "rb") as src, open(dest, "wb") as out:
        dctx.copy_stream(src, out)


def aggregate(zst: str | Path, out_csv: str | Path, tmp_dir: str | Path | None = None) -> pd.DataFrame:
    """Read ``store.sqlite.zst`` and write the per-(model, language) cost table to ``out_csv``."""
    zst, out_csv = Path(zst), Path(out_csv)
    with tempfile.TemporaryDirectory(dir=tmp_dir or zst.parent) as td:
        db = Path(td) / "store.sqlite"
        decompress(zst, db)
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            final = pd.read_sql(FINAL_SQL, con)
            allat = pd.read_sql(ALL_SQL, con)
        finally:
            con.close()
    df = final.merge(allat, on=["model", "lang"], how="left").sort_values(["model", "lang"]).reset_index(drop=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df
