"""Input provenance, ambiguous caches, and interrupted exports."""

import json
from importlib.metadata import version
from zipfile import ZipFile

import pytest

from idneedle_bench import bench
from idneedle_bench.cli import main
from idneedle_bench.storage import atomic_write


def test_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == f"idneedle-bench {version('idneedle-bench')}"


@pytest.mark.parametrize("problem", ["duplicate", "oversized", "unexpected"])
def test_cache_fails_before_loading_ambiguous_arrays(tmp_path, monkeypatch, problem):
    p = tmp_path / "vectors.npz"
    with ZipFile(p, "w") as archive:
        archive.writestr("minilm_docs.npy", b"")
        if problem == "duplicate":
            with pytest.warns(UserWarning, match="Duplicate name"):
                archive.writestr("minilm_docs.npy", b"")
        elif problem == "oversized":
            archive.writestr("bge_docs.npy", bytes(20000))
        else:
            archive.writestr("minilm_docs", b"alias")
    monkeypatch.setattr(bench.np, "load", lambda *a, **k: pytest.fail("unexpected array read"))
    with pytest.raises(ValueError, match=problem):
        bench.cached(p, ["A"], ["A"])


def test_input_changed_during_scoring_cannot_get_new_hash(tmp_path, monkeypatch):
    catalog, queries = tmp_path / "c.csv", tmp_path / "q.jsonl"
    catalog.write_text("id,family,description\nX1,X,part\n")
    queries.write_text(json.dumps(dict(text="X1", target="X1", kind="identifier", variant="v", confuser_type="suffix")))
    monkeypatch.setattr(bench, "encode", lambda *_: {})

    def rank(*_):
        queries.write_text("changed")
        return {"exact-tiered": [[0]]}

    monkeypatch.setattr(bench, "rank", rank)
    with pytest.raises(ValueError, match="q.jsonl: input changed"):
        bench.evaluate(catalog, queries, None, tmp_path)


@pytest.mark.parametrize("target", ["results.json", "card.md"])
def test_output_cannot_overwrite_input(tmp_path, capsys, target):
    source = tmp_path / target
    source.write_text("preserve")
    with pytest.raises(SystemExit) as exc:
        main(["run", "--catalog", str(source), "--queries", "file", "--out", str(tmp_path)])
    assert exc.value.code == 2
    assert "unsafe output path" in capsys.readouterr().err
    assert source.read_text() == "preserve"


def test_failed_write_preserves_previous_file_and_cleans_up(tmp_path):
    target = tmp_path / "card.md"
    target.write_bytes(b"old")
    with pytest.raises(OSError):
        with atomic_write(target) as f:
            f.write(b"partial")
            raise OSError("disk full")
    assert target.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [target]
