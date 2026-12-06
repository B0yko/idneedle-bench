"""Read selected Parquet columns of a pinned ESCI shard. Only the derived JSONL ships."""

import argparse
import hashlib
import json
import re
import struct
import subprocess
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

REV = "385abcc98a42982605a5785943eacbb1b43c1cfa"
SHARD = "products/test-00001-of-00002.parquet"
URL = f"https://huggingface.co/datasets/milistu/amazon-esci-data/resolve/{REV}/{SHARD}"
SIZE = 139408497
CODE = re.compile(
    r"(?<![A-Za-z0-9])(?=[A-Z0-9-]{5,18}(?![A-Za-z0-9-]))(?=[A-Z0-9-]*\d{2})[A-Z]{1,6}-?\d[A-Z0-9-]*[A-Z0-9](?![A-Za-z0-9-])"
)
SKIP = re.compile(r"^(USB|LED|LCD|HDMI|DDR|IPX|RJ|CAT|CR20|LR44|AA[0-9]|B0[0-9A-Z]{8}$)")
EXCLUDED = re.compile(
    r"\b(gun|ammo|rifle|pistol|firearm|bullet|weapon|medical|diabetes|supplement|sex|airsoft)\b", re.I
)


def fetch(cache: Path, start: int, end: int) -> bytes:
    """Immutable byte range; never accept an entire shard as the reply to a range request."""
    path = cache / f"{REV}-{start}-{end}.bin"
    expected = end - start + 1
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            part = Path(tmp) / "download"
            status = subprocess.check_output(
                [
                    "curl",
                    "--http1.1",
                    "-fsSL",
                    "--retry",
                    "3",
                    "--retry-all-errors",
                    "--max-time",
                    "300",
                    "--max-filesize",
                    str(max(expected, 16384)),  # redirects can exceed a tiny column chunk
                    "-r",
                    f"{start}-{end}",
                    "-w",
                    "%{http_code}",
                    f"{URL}?bytes={start}-{end}",
                    "-o",
                    str(part),
                ],
                text=True,
            )
            if status != "206" or part.stat().st_size != expected:
                raise ValueError(f"Expected a {expected}-byte HTTP 206 response; got {status}")
            part.replace(path)
    data = path.read_bytes()
    if len(data) != expected:
        raise ValueError(f"Incomplete cached range: {path}")
    return data


def extract(cache: Path) -> list[dict]:
    cache.mkdir(exist_ok=True, parents=True)
    tail = fetch(cache, SIZE - 8, SIZE - 1)
    if tail[4:] != b"PAR1":
        raise ValueError("Not a Parquet shard")
    footer_at = SIZE - 8 - struct.unpack("<I", tail[:4])[0]
    # Read the footer in restartable pieces too (metadata can exceed a megabyte).
    footer = b"".join(fetch(cache, pos, min(pos + 32768, SIZE) - 1) for pos in range(footer_at, SIZE, 32768))
    schema = pq.ParquetFile(pa.BufferReader(b"PAR1" + footer)).metadata
    keys = ["product_id", "product_title", "product_locale"]
    titles, seen = [], set()
    # Adjacent groups in the English part of the shard. No choices depend on retriever scores.
    with tempfile.TemporaryFile(dir=cache) as sparse:
        sparse.write(b"PAR1")
        sparse.seek(footer_at)
        sparse.write(footer)
        for group in range(100, min(110, schema.num_row_groups)):
            meta = schema.row_group(group)
            for i in range(meta.num_columns):
                col = meta.column(i)
                if col.path_in_schema not in keys:
                    continue
                at = col.dictionary_page_offset if col.has_dictionary_page else col.data_page_offset
                # Limit the size of any repeated transfer on a slow link.
                end = at + col.total_compressed_size
                for start in range(at, end, 32768):
                    stop = min(start + 32768, end) - 1
                    sparse.seek(start)
                    sparse.write(fetch(cache, start, stop))
            sparse.flush()
            sparse.seek(0)
            table = pq.ParquetFile(sparse, pre_buffer=False).read_row_group(group, columns=keys, use_threads=False)
            for idx, row in enumerate(table.to_pylist()):
                title = row["product_title"] or ""
                if row["product_locale"] != "us" or not 20 <= len(title) <= 180 or EXCLUDED.search(title):
                    continue
                codes = [x.group() for x in CODE.finditer(title) if not SKIP.match(x.group())]
                if not codes or row["product_id"] in codes or codes[0] in seen:
                    continue
                seen.add(codes[0])
                titles.append(
                    dict(row_group=group, row_in_group=idx, asin=row["product_id"], title=title, model=codes[0])
                )
                if len(titles) == 24:
                    return titles
            print(f"row group {group}: {len(titles)} distinct title models", flush=True)
    if len(titles) < 8:
        raise ValueError("Too few eligible model numbers in the fixed groups")
    return titles


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--cache-dir", type=Path)
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        titles = extract(args.cache_dir or Path(tmp))
    data = "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in titles).encode()
    args.out.write_bytes(data)
    print(len(titles), hashlib.sha256(data).hexdigest(), args.out, flush=True)


if __name__ == "__main__":
    main()
