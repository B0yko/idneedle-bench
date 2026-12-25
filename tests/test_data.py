import csv
import hashlib
import json
import re
import subprocess
import sys
import unicodedata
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
def test_family_coverage_and_query_classes(dataset):
    rows, qs = load(DATA / dataset / "catalog.csv", DATA / dataset / "queries.jsonl")
    families = {r["id"]: r["family"] for r in rows}
    sizes = Counter(families.values())
    if dataset == "seeded":
        assert sizes.pop("CF-72") == sizes.pop("624") == 3
        assert {k for k, v in families.items() if v == "CF-72"} == {"CF-72", "CF-72-P", "CF-72-C"}
        assert {k for k, v in families.items() if v == "624"} == {"624", "624-2Z", "624-2RS"}
        assert len(sizes) == 48
    else:
        assert len(sizes) == 24
    assert set(sizes.values()) == {2}
    counts = defaultdict(Counter)
    for q in qs:
        counts[q["target"]][q["kind"]] += 1
        if q["kind"] == "description":
            assert normalize_id(families[q["target"]]) not in normalize_id(q["text"])
        assert ("id_bucket" in q) == (q["kind"] == "identifier")
        for field in ("qualifier_mode", "qualifier", "catalog_attribute"):
            assert (field in q) == (q["kind"] == "qualifier")
    assert set(counts) == set(families)
    assert all(c == {"identifier": 5, "qualifier": 2, "description": 1} for c in counts.values())
    variants = {q["variant"] for q in qs}
    assert {"alt_wording", "alt_qualifier"} <= variants
    assert not any(v.startswith("held_out") for v in variants)


@pytest.mark.parametrize("dataset", ["seeded", "esci"])
def test_qualifier_evidence_per_target(dataset):
    rows, qs = load(DATA / dataset / "catalog.csv", DATA / dataset / "queries.jsonl")
    items = {r["id"]: r for r in rows}
    counts = defaultdict(Counter)

    def words(text):
        return set(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))

    for q in qs:
        if q["kind"] != "qualifier":
            continue
        target = items[q["target"]]
        group = [r for r in rows if r["family"] == target["family"] and r != target]
        family, qual = target["family"], q["qualifier"]
        assert family in q["text"] and qual in q["text"] and words(qual)
        assert target["description"].endswith(q["catalog_attribute"] + ".")
        # The family stem may itself be an item, but the query must not name a suffixed ID.
        assert all(r["id"] not in q["text"] for r in [target, *group] if r["id"] != family)
        desc = words(target["description"])
        mode = q["qualifier_mode"]
        counts[target["id"]][mode] += 1
        if mode == "paraphrase":
            assert q["text"] == f"{family} {qual}"
            assert not words(qual) & desc
        else:
            others = set.union(*(words(r["description"]) for r in group))
            assert (words(qual) & desc) - others
    assert set(counts) == set(items)
    assert all(c == {"lexical": 1, "paraphrase": 1} for c in counts.values())
    by_text = defaultdict(set)
    for q in qs:
        if q["kind"] == "qualifier":
            by_text[q["text"]].add(q["target"])
    assert all(len(targets) == 1 for targets in by_text.values())


@pytest.mark.parametrize("dataset", ["seeded", "esci"])
def test_id_exclusions_follow_actual_strings(dataset):
    rows, qs = load(DATA / dataset / "catalog.csv", DATA / dataset / "queries.jsonl")
    family = {r["id"]: r["family"] for r in rows}
    by_key = defaultdict(set)
    for item in family:
        by_key[normalize_id(item)].add(item)
    sep_families = {
        family[item]
        for item in family
        if any(other != item and family[other] == family[item] for other in by_key[normalize_id(item)])
    }
    counts = Counter()
    for q in qs:
        if q["kind"] != "identifier":
            continue
        item, text = q["target"], q["text"]
        sep = family[item] in sep_families
        noisy_id = text.removeprefix("Part ") if text.startswith("Part ") else None
        collision = noisy_id in family and noisy_id != item
        assert q["id_bucket"] == ("separator_family" if sep else "ocr_collision" if collision else "recoverable")
        assert (q["variant"] == "ocr_collision") == collision
        assert (q["variant"] == "unchanged_lookup") == (noisy_id == item)
        if q["variant"] == "unchanged_separator_form":
            assert text == item == re.sub("[- ]", "", item)
        if q["variant"] == "separators_dropped":
            assert text != item
        if q["variant"] in {"separators_dropped", "separator_collision"}:
            assert text == re.sub("[- ]", "", item)
            assert (q["variant"] == "separator_collision") == (len(by_key[normalize_id(text)]) > 1)
        counts[q["id_bucket"]] += 1
    assert set(counts) == {"recoverable", "separator_family", "ocr_collision"}
    assert sum(q["variant"] == "separator_collision" for q in qs) == 2 * len(sep_families) > 0
    if dataset == "seeded":
        assert any(
            q["text"] == "Part 624" and q["id_bucket"] == "recoverable" and q["variant"] == "unchanged_lookup"
            for q in qs
        )


def test_base_item_does_not_own_all_family_stem_queries():
    _, qs = load(DATA / "seeded/catalog.csv", DATA / "seeded/queries.jsonl")
    targets = {q["text"]: q["target"] for q in qs if q["confuser_type"] == "base_variant"}
    assert targets["624"] == targets["624 uncovered rolling elements"] == "624"
    assert targets["624 with metal shields"] == targets["624 two shielded faces"] == "624-2Z"
    assert targets["624 with rubber seals"] == targets["624 two elastomer closures"] == "624-2RS"


def run_esci_fixture(tmp_path, models, title="Fixture"):
    (tmp_path / "esci-titles.jsonl").write_text(
        "".join(json.dumps({"model": m, "title": f"{m} {title}"}) + "\n" for m in models)
    )
    return subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools/build_data.py"),
            "--dataset",
            "esci",
            "--source",
            str(tmp_path),
            "--out",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
    )


def test_separator_collision_between_different_families_is_not_recoverable(tmp_path):
    # Slots 3 and 9 have -K/-L. Otherwise both AX-470-K and AX470-K get the same
    # separator-free query AX470K, with conflicting targets *inside* the headline.
    models = [f"QX{100 + i}" for i in range(10)]
    models[3], models[9] = "AX-470", "AX470"
    result = run_esci_fixture(tmp_path, models)
    assert result.returncode != 0 and "across families" in result.stderr, result.stdout


def test_noise_can_collide_outside_target_family(tmp_path):
    # Families at slots 3 and 9 get -K/-L, neither is an OCR-rule family.
    result = run_esci_fixture(tmp_path, ["A", "C", "D", "P8", "E", "F", "G", "H", "J", "PB"])
    assert result.returncode == 0, result.stderr
    _, qs = load(tmp_path / "esci/catalog.csv", tmp_path / "esci/queries.jsonl")
    collisions = {(q["target"], q["text"]) for q in qs if q.get("id_bucket") == q["variant"] == "ocr_collision"}
    for a, b in (("P8", "PB"), ("PB", "P8")):
        for suffix in ("-K", "-L"):
            assert (a + suffix, "Part " + b + suffix) in collisions


@pytest.mark.parametrize(
    ("title", "error"), [("ＲＯＵＮＤ-box", "paraphrase overlaps"), ("CIRCULAR-box", "no distinguishing token")]
)
def test_reject_qualifier_contamination_in_source_title(tmp_path, title, error):
    result = run_esci_fixture(tmp_path, ["MODEL7"], title)
    assert result.returncode != 0 and error in result.stderr


def test_every_pair_edit_and_glyph_rule():
    rows, qs = load(DATA / "seeded/catalog.csv", DATA / "seeded/queries.jsonl")
    pairs = defaultdict(list)
    rules = {q["target"]: q["confuser_type"] for q in qs}
    for r in rows:
        if rules[r["id"]] != "base_variant":  # Base families are not one-character pairs.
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
