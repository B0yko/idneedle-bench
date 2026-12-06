import socket
from pathlib import Path

import numpy as np
import pytest

from idneedle_bench import bench
from idneedle_bench.cli import main
from idneedle_bench.corpus import DATA, load
from idneedle_bench.encode import MODELS, fingerprint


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
    assert "delta_ci95" in (tmp_path / "results.json").read_text()
    assert "hit@1" in (tmp_path / "card.md").read_text()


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
