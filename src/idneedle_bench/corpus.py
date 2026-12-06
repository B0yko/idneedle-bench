"""Input validation. Gold labels are never passed to a retriever."""

import csv
import json
from pathlib import Path

DATA = Path(__file__).parent / "data"
KINDS = ("identifier", "qualifier", "description")
Row = dict[str, str]


def require(row: Row, fields: tuple[str, ...], where: str) -> None:
    for key in fields:
        if not isinstance(row.get(key), str) or not row[key].strip():
            raise ValueError(f"{where}: missing or blank {key!r}")


def load(catalog: Path, queries: Path) -> tuple[list[Row], list[Row]]:
    with catalog.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, strict=True))
    seen: set[str] = set()
    for i, row in enumerate(rows, 2):
        require(row, ("id", "family", "description"), f"{catalog}:{i}")
        if row["id"] in seen:
            raise ValueError(f"{catalog}:{i}: duplicate id {row['id']!r}")
        seen.add(row["id"])
    labels = []
    with queries.open(encoding="utf-8-sig") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            where = f"{queries}:{i}"
            try:
                q = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{where}: {exc.msg}") from exc
            if not isinstance(q, dict):
                raise ValueError(f"{where}: expected a JSON object")
            require(q, ("text", "target", "kind", "variant", "confuser_type"), where)
            if q["target"] not in seen:
                raise ValueError(f"{where}: unknown target {q['target']!r}")
            if q["kind"] not in KINDS:
                raise ValueError(f"{where}: expected kind in {KINDS}")
            for field, kind, choices in (
                ("id_bucket", "identifier", ("recoverable", "ocr_collision", "separator_family")),
                ("qualifier_mode", "qualifier", ("lexical", "paraphrase")),
            ):
                if field in q and (q["kind"] != kind or q[field] not in choices):
                    raise ValueError(f"{where}: {field} must be one of {choices} on {kind} rows")
            labels.append(q)
    if not rows or not labels:
        raise ValueError("catalog and queries must both be nonempty")
    return rows, labels
