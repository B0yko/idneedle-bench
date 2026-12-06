"""The re-encode check compares rankings, not bytes, and never needs model weights in this suite."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from idneedle_bench import encode as enc

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("check_reencode", ROOT / "tools" / "check_reencode.py")
cr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cr)

FAMILIES = 15
DIM = 16


def _dataset(folder: Path) -> tuple[list[str], list[str], dict]:
    """30 items in 15 two-item families, one query per item; query vectors sit next to their target's vector."""
    folder.mkdir(parents=True)
    rows = [(f"QX-{f:02d}{s}", f"QX-{f:02d}", f"part {f} variant {s}") for f in range(FAMILIES) for s in "AB"]
    with (folder / "catalog.csv").open("w", encoding="utf-8", newline="") as handle:
        handle.write("id,family,description\n" + "".join(f"{i},{fam},{d}\n" for i, fam, d in rows))
    queries = [
        {
            "text": f"{i} please",
            "target": i,
            "kind": "identifier" if n % 2 else "qualifier",
            "variant": "exact",
            "confuser_type": "suffix",
        }
        for n, (i, _, _) in enumerate(rows)
    ]
    (folder / "queries.jsonl").write_text("".join(json.dumps(q) + "\n" for q in queries), encoding="utf-8")
    docs = [f"{i} {d}" for i, _, d in rows]
    texts = [q["text"] for q in queries]
    rng = np.random.default_rng(5)
    arrays = {"input_sha256": np.array(enc.fingerprint(docs, texts))}
    for model in enc.MODELS:
        d = rng.standard_normal((len(docs), DIM))
        q = d + 0.05 * rng.standard_normal(d.shape)
        arrays[f"{model}_docs"] = (d / np.linalg.norm(d, axis=1, keepdims=True)).astype(np.float32)
        arrays[f"{model}_queries"] = (q / np.linalg.norm(q, axis=1, keepdims=True)).astype(np.float32)
    np.savez_compressed(folder / "vectors.npz", **arrays)
    return docs, texts, arrays


@pytest.fixture
def data(tmp_path):
    root = tmp_path / "data"
    docs, texts, arrays = _dataset(root / "toy")
    return root, docs, texts, arrays


def _fresh(arrays: dict, change=lambda name, side, matrix: matrix) -> dict:
    return {
        m: (change(m, "docs", arrays[f"{m}_docs"].copy()), change(m, "queries", arrays[f"{m}_queries"].copy()))
        for m in enc.MODELS
    }


def _run(monkeypatch, root: Path, tmp_path: Path, fresh: dict, *args: str) -> tuple[int, dict, list]:
    calls = []

    def encoder(documents, queries, cache_dir):
        calls.append((documents, queries, cache_dir))
        return fresh

    monkeypatch.setattr(enc, "encode", encoder)
    out = tmp_path / "report.json"
    code = cr.main(["toy", "--data-dir", str(root), "--cache-dir", str(tmp_path / "cache"), "--json", str(out), *args])
    return code, (json.loads(out.read_text()) if out.exists() else {}), calls


def test_identical_reencode_passes_exact_gate_and_leaves_archive_alone(monkeypatch, tmp_path, data, capsys):
    root, docs, texts, arrays = data
    archive = root / "toy" / "vectors.npz"
    before = archive.read_bytes()
    code, report, calls = _run(monkeypatch, root, tmp_path, _fresh(arrays), "--gate", "exact")
    assert code == 0 and report["passed"] and report["gate"] == "exact"
    assert calls == [(docs, texts, tmp_path / "cache")]  # the encoder sees the documents and queries, nothing else
    toy = report["datasets"]["toy"]
    assert all(d["bit_identical"] for d in toy["vector_drift"].values())
    assert set(toy["methods"]) >= {*enc.MODELS, "fts5"}
    for stats in toy["methods"].values():
        assert stats["top1_agreement"] == stats["topk_order_agreement"] == stats["outcome_agreement"] == 1.0
        assert stats["changed_queries"] == stats["worst_shift"] == 0 and not stats["failures"]
    assert archive.read_bytes() == before
    assert not (tmp_path / "cache").exists()
    assert "gate `exact` passed" in capsys.readouterr().out


def test_float_noise_is_not_bit_identical_but_ranks_the_same(monkeypatch, tmp_path, data):
    root, _, _, arrays = data
    fresh = _fresh(arrays, lambda m, side, x: x + np.float32(1e-7))
    code, report, _ = _run(monkeypatch, root, tmp_path, fresh)
    assert code == 0 and report["gate"] == "stable"
    drift = report["datasets"]["toy"]["vector_drift"]
    assert not any(d["bit_identical"] for d in drift.values())
    assert all(0 < d["max_abs_diff"] < 1e-6 for d in drift.values())


def test_vectors_in_another_row_order_fail_the_default_gate(monkeypatch, tmp_path, data):
    root, _, _, arrays = data
    order = np.random.default_rng(1).permutation(2 * FAMILIES)
    fresh = _fresh(arrays, lambda m, side, x: x[order] if side == "docs" else x)
    code, report, _ = _run(monkeypatch, root, tmp_path, fresh)
    assert code == 1 and not report["passed"]
    methods = report["datasets"]["toy"]["methods"]
    for name in enc.MODELS:
        assert methods[name]["failures"] and methods[name]["top1_agreement"] < 0.5
        assert methods[name]["examples"][0]["outcome_changed"]
    # Lexical retrievers ignore vectors: identical in both passes.
    assert methods["fts5"]["changed_queries"] == 0 and not methods["fts5"]["failures"]


def test_stale_archive_stops_before_encoding(monkeypatch, tmp_path, data):
    root, _, _, arrays = data
    queries = root / "toy" / "queries.jsonl"
    queries.write_text(queries.read_text().replace("please", "pls", 1), encoding="utf-8")
    code, report, calls = _run(monkeypatch, root, tmp_path, _fresh(arrays))
    assert code == 2 and report == {} and calls == []


def test_mismatched_fresh_shapes_are_an_input_error(monkeypatch, tmp_path, data):
    root, _, _, arrays = data
    code, _, _ = _run(monkeypatch, root, tmp_path, _fresh(arrays, lambda m, side, x: x[:-1]))
    assert code == 2


QUERIES = [{"text": f"q{i}", "target": t, "kind": "identifier"} for i, t in enumerate(["a", "c", "e", "a"])]
IDS = ["a", "b", "c", "d", "e"]
FAMS = ["f1", "f1", "f2", "f2", "f3"]


def test_compare_measures_top1_sets_order_and_shift():
    old = [[0, 1, 2], [2, 3], [4], [0, 3]]
    new = [[1, 0, 2], [2, 3], [], [0, 4]]
    s = cr.compare(old, new, QUERIES, IDS, FAMS)
    assert s["top1_agreement"] == 0.5  # queries 1 and 3
    assert s["topk_set_agreement"] == 0.5  # queries 0 and 1
    assert s["topk_order_agreement"] == 0.25
    assert s["mean_topk_overlap"] == pytest.approx((1 + 1 + 0 + 0.5) / 4, abs=1e-6)
    assert s["worst_shift"] == 1 and s["worst_top1_shift"] == 1
    assert s["committed_top1_lost"] == 1  # query 2: "e" was first, the fresh list is empty
    assert s["changed_queries"] == 3
    # Query 0 lost its hit to the sibling, query 2 lost its hit: two outcome changes, hit@1 down by two.
    group = s["rate_drift"]["identifier"]
    assert group["outcomes_changed"] == 2 and group["count_change"]["hit@1"] == -2
    assert group["count_change"]["wrong@1"] == 1
    assert s["examples"][0]["outcome_changed"] and s["examples"][0]["committed"] == ["a", "b", "c"]
    assert s["examples"][0]["first_difference"] == 0


def test_cancelling_outcome_changes_still_count():
    # One query gains its hit, another loses it: net hit@1 unchanged, two outcomes changed.
    queries = [{"text": "x", "target": "a", "kind": "qualifier"}, {"text": "y", "target": "c", "kind": "qualifier"}]
    s = cr.compare([[1, 0], [2, 3]], [[0, 1], [3, 2]], queries, IDS, FAMS)
    group = s["rate_drift"]["qualifier"]
    assert group["count_change"]["hit@1"] == 0 and group["outcomes_changed"] == 2
    assert cr.verdict(s, "stable") and s["committed_top1_lost"] == 0


@pytest.mark.parametrize(("queries", "allowed"), [(10, 1), (48, 1), (96, 1), (100, 2), (480, 9), (672, 13)])
def test_stable_gate_allows_two_percent_and_at_least_one_query(queries, allowed):
    assert cr.allowed_change(queries) == allowed

    def stats(changed: int) -> dict:
        return {
            "rate_drift": {"identifier": {"queries": queries, "outcomes_changed": changed, "count_change": {}}},
            "mean_topk_overlap": 1.0,
            "committed_top1_lost": 0,
            "changed_queries": changed,
            "queries": queries,
        }

    assert cr.verdict(stats(allowed), "stable") == []
    assert cr.verdict(stats(allowed + 1), "stable")
    assert cr.verdict(stats(1), "exact") == [f"1/{queries} ranked lists differ"]


def test_order_change_below_first_place_fails_only_the_exact_gate():
    old, new = [[0, 1, 2, 3]], [[0, 1, 3, 2]]
    s = cr.compare(old, new, [{"text": "q", "target": "a", "kind": "identifier"}], IDS, FAMS)
    assert s["top1_agreement"] == 1.0 and s["topk_order_agreement"] == 0.0 and s["outcome_agreement"] == 1.0
    assert s["examples"][0]["first_difference"] == 2 and s["examples"][0]["fresh"] == ["a", "b", "d"]
    assert cr.verdict(s, "stable") == [] and cr.verdict(s, "exact")


def test_low_overlap_fails_even_with_unchanged_outcomes():
    queries = [{"text": "q", "target": "e", "kind": "identifier"}]
    s = cr.compare([[0, 1, 2]], [[0, 3, 2]], queries, IDS, FAMS)  # target "e" and its family are in neither list
    assert s["outcome_agreement"] == 1.0 and s["mean_topk_overlap"] < cr.MIN_OVERLAP
    assert any("overlap" in reason for reason in cr.verdict(s, "stable"))


def test_perturb_calibrates_without_a_model(monkeypatch, tmp_path, data):
    root, _, _, arrays = data
    monkeypatch.setattr(enc, "encode", lambda *a: pytest.fail("calibration must not encode"))
    base = ["toy", "--data-dir", str(root), "--json", str(tmp_path / "r.json")]
    assert cr.main([*base, "--perturb", "0"]) == 0
    report = json.loads((tmp_path / "r.json").read_text())
    assert "calibration" in report["fresh"]
    assert all(m["changed_queries"] == 0 for m in report["datasets"]["toy"]["methods"].values())
    assert cr.main([*base, "--perturb", "2"]) == 1  # unrelated directions: rankings must not pass
    moved = cr.perturbed({"m": (arrays["minilm_docs"], arrays["minilm_queries"])}, 0.01)["m"][0]
    cosine = np.einsum("ij,ij->i", moved.astype(np.float64), arrays["minilm_docs"].astype(np.float64))
    assert np.allclose(np.linalg.norm(moved, axis=1), 1, atol=1e-6) and cosine.min() > 0.9999
