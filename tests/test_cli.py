import socket
from pathlib import Path

import numpy as np
import pytest

from idneedle_bench import bench
from idneedle_bench.cli import main
from idneedle_bench.corpus import DATA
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


def test_qualifier_requires_more_than_a_bare_exact_lookup():
    result = bench.bundled()
    for ds in result.values():
        assert ds["classes"]["qualifier"]["methods"]["exact"]["hit@1"]["rate"] < 1
        assert all(len(k["methods"]) == len(MODELS) + 6 for k in ds["classes"].values())
