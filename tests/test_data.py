import csv
import hashlib
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pytest

from idneedle_bench.corpus import DATA, load
from idneedle_bench.rank import normalize_id

ROOT = Path(__file__).resolve().parents[1]


def test_generator_byte_reproducibility(tmp_path):
    subprocess.run([sys.executable, str(ROOT / "tools/build_data.py"), "--out", str(tmp_path)], check=True)

    def digest(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    for ds in ("seeded", "esci"):
        for file in ("catalog.csv", "queries.jsonl"):
            assert digest(DATA / ds / file) == digest(tmp_path / ds / file)
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools/build_data.py"),
            "--seed",
            "99",
            "--out",
            str(tmp_path),
            "--dataset",
            "seeded",
        ],
        check=True,
    )
    assert (tmp_path / "seeded/catalog.csv").read_bytes() != (DATA / "seeded/catalog.csv").read_bytes()


@pytest.mark.parametrize("dataset", ["seeded", "esci"])
def test_balanced_pairs_and_query_classes(dataset):
    rows, qs = load(DATA / dataset / "catalog.csv", DATA / dataset / "queries.jsonl")
    families = {r["id"]: r["family"] for r in rows}
    assert set(Counter(families.values()).values()) == {2}
    if dataset == "seeded":
        assert len(set(families.values())) >= 40
    else:
        assert len(set(families.values())) >= 8
    counts = defaultdict(Counter)
    for q in qs:
        counts[q["target"]][q["kind"]] += 1
        if q["kind"] == "description":
            assert normalize_id(families[q["target"]]) not in normalize_id(q["text"])
        if q["kind"] == "qualifier":
            assert families[q["target"]] in q["text"] and q["target"] not in q["text"]
    assert set(counts) == set(families)
    assert all(c == {"identifier": 5, "qualifier": 1, "description": 1} for c in counts.values())
    assert {"held_out_wording", "held_out_qualifier"} <= {q["variant"] for q in qs}


def test_every_pair_edit_and_glyph_rule():
    rows, qs = load(DATA / "seeded/catalog.csv", DATA / "seeded/queries.jsonl")
    pairs = defaultdict(list)
    rules = {q["target"]: q["confuser_type"] for q in qs}
    for r in rows:
        pairs[(r["family"], rules[r["id"]])].append(r["id"][len(r["family"]) :])
    checks = defaultdict(set)
    for (_, rule), endings in pairs.items():
        a, b = sorted(endings, key=lambda s: (len(s), s))
        assert (len(a) == len(b) and sum(x != y for x, y in zip(a, b)) == 1) or (
            len(b) == len(a) + 1 and any(b[:i] + b[i + 1 :] == a for i in range(len(b)))
        )
        checks[rule].add(frozenset(endings))
    assert checks == {
        "ocr": {frozenset(("-" + a, "-" + b)) for a, b in [("B", "8"), ("O", "0"), ("I", "1"), ("S", "5")]},
        "hyphen": {frozenset(("-X1", " X1")), frozenset(("-X1", "-X-1"))},
        "leading-zero": {frozenset(("-1", "-01"))},
        "suffix": {frozenset(("-K", "-L"))},
        "regional": {frozenset(("-EU", "-AU"))},
        "superseded": {frozenset(("-R2", "-R3"))},
    }


def test_each_esci_item_contains_its_attributed_source_title():
    titles = {r["model"]: r for r in map(json.loads, (DATA / "source/esci-titles.jsonl").read_text().splitlines())}
    rows = list(csv.DictReader((DATA / "esci/catalog.csv").read_text().splitlines()))
    assert set(titles) == {r["family"] for r in rows}
    assert len({r["asin"] for r in titles.values()}) == len(titles)
    for row in rows:
        source = titles[row["family"]]
        assert source["model"] in source["title"]
        assert row["description"].startswith(source["title"] + " | Constructed inventory variant:")
