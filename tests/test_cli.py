import json
import os
import socket
from pathlib import Path

import numpy as np
import pytest

from idneedle_bench import bench
from idneedle_bench.cli import main
from idneedle_bench.corpus import DATA, load
from idneedle_bench.encode import MODELS, fingerprint
from idneedle_bench.metrics import BOOT_REPS, BOOT_SEED, REFERENCE, measure


def test_offline_demo_matches_readme(monkeypatch, capsys):
    def no_network(*args, **kwargs):
        pytest.fail("network use in demo")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(bench, "encode", no_network)
    main(["demo"])
    output = capsys.readouterr().out
    readme = (Path(__file__).parents[1] / "README.md").read_text()
    assert f"```text\n{output}```" in readme
    assert all(model in output for model in MODELS)
    assert all(title in output for title in bench.TITLES.values())


@pytest.mark.parametrize("eligible", [False, True])
def test_first_paraphrase_exact_miss_rerank_hit(eligible):
    rows = [{"id": "A", "family": "AB"}, {"id": "B", "family": "AB"}]
    # Lexical recovery, both hit, regression, both miss, then (optionally) two recoveries.
    modes = ["lexical", "paraphrase", "paraphrase", "paraphrase"] + ["paraphrase"] * (2 if eligible else 0)
    queries = [{"text": str(i), "target": "A", "qualifier_mode": mode} for i, mode in enumerate(modes)]
    ranks = {k: [[0]] * len(queries) for k in ("minilm", "ngram", "rrf-minilm", "rrf-bge")}
    ranks["exact-tiered"] = [[1], [0], [0], [1], [], [1]][: len(queries)]
    ranks["exact+rerank"] = [[0], [0], [1], [1], [0], [0]][: len(queries)]
    examples = bench.examples(rows, queries, ranks)
    if eligible:
        assert examples["paraphrase"]["query"] == "4"
        assert examples["paraphrase"]["first"]["exact-tiered"] is None
    else:
        assert "paraphrase" not in examples


@pytest.mark.skipif("IDNEEDLE_MODEL_DIR" not in os.environ, reason="requires cached CPU models")
def test_custom_ocr_example_with_cached_cpu_models(monkeypatch):
    def no_network(*args, **kwargs):
        pytest.fail("cached CPU inference must not download weights")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    folder = Path(__file__).parents[1] / "examples"
    result = bench.evaluate(
        folder / "catalog.csv", folder / "queries.jsonl", None, Path(os.environ["IDNEEDLE_MODEL_DIR"])
    )
    assert result["examples"]["identifier"] == {
        "query": "PX728",
        "target": "PX-72-8",
        "first": {"minilm": "PX-72-B", "exact-tiered": "PX-72-8"},
    }


def test_cache_rejects_reordering(tmp_path):
    p = tmp_path / "vectors.npz"
    np.savez(p, input_sha256=fingerprint(["A", "B"], ["query"]))
    with pytest.raises(ValueError, match="stale cache"):
        bench.cached(p, ["B", "A"], ["query"])


def test_run_custom(tmp_path):
    p = DATA / "esci"
    main(
        [
            "run",
            "--catalog",
            str(p / "catalog.csv"),
            "--queries",
            str(p / "queries.jsonl"),
            "--vectors",
            str(p / "vectors.npz"),
            "--out",
            str(tmp_path),
        ]
    )
    payload = (tmp_path / "results.json").read_text()
    assert "delta_ci95" in payload
    assert "hit@1" in (tmp_path / "card.md").read_text()
    result = json.loads(payload)
    bundled = json.loads((Path(__file__).parents[1] / "results/results.json").read_text())
    assert result["classes"] == bundled["datasets"]["esci"]["classes"]
    assert result["bootstrap"] == {
        "unit": "family",
        "replicates": BOOT_REPS,
        "seed": BOOT_SEED,
        "reference": REFERENCE,
    }


@pytest.mark.parametrize("bucket", ["ocr_collision", "recoverable"])
def test_partial_annotations_do_not_hide_full_pools(bucket):
    cat = [{"id": a, "family": "X"} for a in ("X1", "X2")]
    q = {"target": "X1", "variant": "v", "confuser_type": "suffix"}
    rows = [
        q | {"kind": "identifier", "id_bucket": bucket},
        q | {"kind": "identifier"},
        q | {"kind": "qualifier", "qualifier_mode": "lexical"},
        q | {"kind": "qualifier"},
    ]
    text = bench.grid(measure(cat, rows, {REFERENCE: [[1], [0], [0], [1]]}), "partial")
    assert "2 all ID / 2 identifier queries" in text
    assert "qual hit@1" in text and "lex hit@1" in text
    assert text.splitlines()[-1].split()[1:4] == ["50.0%"] * 3


@pytest.mark.parametrize("fault", ["empty", "truncated", "npy", "zero", "scaled", "integer", "wrong-width"])
def test_invalid_cache_fails_before_writing_scores(tmp_path, capsys, fault):
    p = tmp_path / "vectors.npz"
    catalog, queries = tmp_path / "catalog.csv", tmp_path / "queries.jsonl"
    catalog.write_text("id,family,description\nX1,X,part\n")
    queries.write_text('{"text":"X1","target":"X1","kind":"identifier","variant":"v","confuser_type":"suffix"}')
    if fault == "empty":
        p.write_bytes(b"")
    elif fault == "truncated":
        p.write_bytes(b"PK\x03\x04broken")
    elif fault == "npy":
        with p.open("wb") as handle:
            np.save(handle, np.ones(1))
    else:
        unit = np.eye(1, 384, dtype=np.float32)
        arrays = {f"{m}_{s}": unit for m in MODELS for s in ("docs", "queries")}
        if fault == "wrong-width":
            arrays["bge_queries"] = arrays["bge_docs"] = unit[:, :10]
        elif fault == "integer":
            arrays["minilm_docs"] = unit.astype(np.int32)
        else:
            arrays["bge_queries"] = unit * (0 if fault == "zero" else 2)
        np.savez(p, input_sha256=fingerprint(["X1 part"], ["X1"]), **arrays)

    out = tmp_path / "out"
    with pytest.raises(SystemExit) as exc:
        main(["run", "--catalog", str(catalog), "--queries", str(queries), "--vectors", str(p), "--out", str(out)])
    assert exc.value.code == 2 and "vectors.npz" in capsys.readouterr().err
    assert not out.exists()


def test_cli_reports_missing_file(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["run", "--catalog", "missing.csv", "--queries", "missing.jsonl"])
    assert exc.value.code == 2
    assert "missing.csv" in capsys.readouterr().err


@pytest.mark.parametrize("dataset", bench.BUNDLES)
def test_rerank_uses_the_paraphrase_to_switch_between_correct_siblings(dataset):
    # A family-only tie order cannot hit two distinct targets for the same stem.
    # This empirical guard fails if semantic reranking is disabled or ignores the attribute.
    p = DATA / dataset
    rows, qs = load(p / "catalog.csv", p / "queries.jsonl")
    texts = [q["text"] for q in qs]
    vectors = bench.cached(p / "vectors.npz", [r["id"] + " " + r["description"] for r in rows], texts)
    indices = [i for i, q in enumerate(qs) if q.get("qualifier_mode") == "paraphrase"]
    ranks = bench.rank(rows, [texts[i] for i in indices], {k: (a, b[indices]) for k, (a, b) in vectors.items()})
    correct: dict[str, set[str]] = {}
    for i, ranking in zip(indices, ranks["exact+rerank"], strict=True):
        if ranking and rows[ranking[0]]["id"] == qs[i]["target"]:
            hit = rows[ranking[0]]
            correct.setdefault(hit["family"], set()).add(hit["id"])
    assert any(len(ids) > 1 for ids in correct.values()), "no family changes to another correct sibling on a paraphrase"
