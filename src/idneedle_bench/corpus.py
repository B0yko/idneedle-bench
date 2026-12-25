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


def _unique_fields(pairs: list[tuple[str, str]]) -> Row:
    row = {}
    for key, value in pairs:
        if key in row:
            raise ValueError(f"duplicate JSON field {key!r}")
        row[key] = value
    return row


def load(catalog: Path, queries: Path, *, features_only: bool = False) -> tuple[list[Row], list[Row]]:
    """Parse both inputs consistently; encoding needs only IDs, descriptions and query text."""
    fields = ("id", "description") if features_only else ("id", "family", "description")
    rows = []
    seen: set[str] = set()
    with catalog.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        headers = reader.fieldnames or []
        if len(set(headers)) != len(headers):
            raise ValueError(f"{catalog}:1: duplicate CSV header")
        for row in reader:
            where = f"{catalog}:{reader.line_num}"
            if None in row:
                raise ValueError(f"{where}: extra CSV field (quote text containing commas)")
            require(row, fields, where)
            if row["id"] in seen:
                raise ValueError(f"{where}: duplicate id {row['id']!r}")
            seen.add(row["id"])
            rows.append(row)
    labels = []
    with queries.open(encoding="utf-8-sig") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            where = f"{queries}:{i}"
            try:
                q = json.loads(line, object_pairs_hook=_unique_fields)
            except ValueError as exc:
                raise ValueError(f"{where}: {exc}") from exc
            if not isinstance(q, dict):
                raise ValueError(f"{where}: expected a JSON object")
            require(q, ("text",), where)
            if features_only:
                labels.append(q)
                continue
            require(q, ("target", "kind", "variant", "confuser_type"), where)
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
