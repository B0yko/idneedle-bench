"""Encoder contract tests: no network or optional runtimes in the regular suite."""

import csv
import hashlib
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from idneedle_bench import encode as e


def test_fingerprint_delimits_fields_and_respects_order():
    assert e.MODELS == ("minilm", "bge")
    assert e.fingerprint(["Ω", "a"], ["b"]) == hashlib.sha256('[["Ω","a"],["b"]]'.encode()).hexdigest()
    assert (
        len({e.fingerprint(d, q) for d, q in [(["a", "b"], []), (["b", "a"], []), (["ab"], []), (["a"], ["b"])]}) == 4
    )


def test_pooling_and_normalization():
    hidden = np.array([[[0.0, 3.0], [4.0, 0.0]]], dtype=np.float32)
    np.testing.assert_allclose(e._pool(hidden, "minilm"), [0.8, 0.6])
    np.testing.assert_array_equal(e._pool(hidden, "bge"), [0, 1])
    with pytest.raises(ValueError, match="Invalid"):
        e._pool(hidden * 0, "bge")


def test_missing_extra_fails_before_network(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    with pytest.raises(RuntimeError, match="optional encoder dependencies"):
        e.encode(["part"], ["query"], tmp_path)
    assert not list(tmp_path.iterdir())


def test_asset_pin_and_offline_cache(monkeypatch, tmp_path):
    payload = b"fixed test bytes"
    asset = e._File("onnx/example.onnx", len(payload), hashlib.sha256(payload).hexdigest())
    model = e._SPECS["minilm"]
    urls = []

    def fetch(url, timeout):
        urls.append(url)
        return io.BytesIO(payload)

    monkeypatch.setattr(e.urllib.request, "urlopen", fetch)
    monkeypatch.setattr(e.shutil, "disk_usage", lambda _: SimpleNamespace(free=e._FLOOR + len(payload)))
    path = e._asset(tmp_path, model, asset)
    assert path.read_bytes() == payload
    assert e._asset(tmp_path, model, asset) == path
    path.write_bytes(b"!" * len(payload))
    with pytest.raises(ValueError, match="cached"):
        e._asset(tmp_path, model, asset)
    assert urls == [f"https://huggingface.co/{model.repo}/resolve/{model.revision}/{asset.path}"]


@pytest.mark.parametrize("data", [b"long", b"ab", b"XYZ"])
def test_bad_download_never_becomes_cache(monkeypatch, tmp_path, data):
    asset = e._File("file", 3, hashlib.sha256(b"abc").hexdigest())
    monkeypatch.setattr(e.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(data))
    monkeypatch.setattr(e.shutil, "disk_usage", lambda _: SimpleNamespace(free=e._FLOOR + 3))
    with pytest.raises(ValueError):
        e._asset(tmp_path, e._SPECS["bge"], asset)
    assert not list(tmp_path.iterdir())


def test_disk_floor_precedes_download(monkeypatch, tmp_path):
    monkeypatch.setattr(e.shutil, "disk_usage", lambda _: SimpleNamespace(free=e._FLOOR))
    monkeypatch.setattr(e.urllib.request, "urlopen", lambda *a, **k: pytest.fail("must not download"))
    model = e._SPECS["minilm"]
    with pytest.raises(OSError, match="3 GiB"):
        e._asset(tmp_path, model, model.graph)


def test_regenerate_archive_stable_and_only_text_features(monkeypatch, tmp_path):
    (tmp_path / "catalog.csv").write_text('id,description\n0-A,"part, 24 V"\n0-B,part two\n', encoding="utf-8")
    (tmp_path / "queries.jsonl").write_text('\n{"text":"which Ω?","target":"0-B"}\n\t \n', encoding="utf-8")
    docs, qs = ["0-A part, 24 V", "0-B part two"], ["which Ω?"]

    def stub(documents, queries, cache_dir):
        assert (documents, queries, cache_dir) == (docs, qs, tmp_path)
        return {key: (np.ones((2, 1), dtype="f4"), np.ones((1, 1), dtype="f4")) for key in e.MODELS}

    monkeypatch.setattr(e, "encode", stub)
    monkeypatch.setattr(e.shutil, "disk_usage", lambda _: SimpleNamespace(free=e._FLOOR * 2))
    path = e.regenerate(tmp_path, tmp_path)
    first = path.read_bytes()
    assert e.main([str(tmp_path), "--cache-dir", str(tmp_path)]) == 0
    assert path.read_bytes() == first
    with np.load(path, allow_pickle=False) as archive:
        assert set(archive.files) == {"input_sha256", "minilm_docs", "minilm_queries", "bge_docs", "bge_queries"}
        assert archive["input_sha256"].item() == e.fingerprint(docs, qs)
        assert archive["bge_docs"].shape == (2, 1)
        assert archive["minilm_queries"].shape == (1, 1)


@pytest.mark.parametrize("name", ["seeded", "esci"])
def test_bundled_vectors_match_inputs_and_normalization(name):
    folder = Path(e.__file__).parent / "data" / name
    with (folder / "catalog.csv").open(encoding="utf-8-sig", newline="") as handle:
        docs = [f"{r['id']} {r['description']}" for r in csv.DictReader(handle)]
    with (folder / "queries.jsonl").open(encoding="utf-8-sig") as handle:
        queries = [json.loads(line)["text"] for line in handle]
    with np.load(folder / "vectors.npz", allow_pickle=False) as cache:
        assert cache["input_sha256"].item() == e.fingerprint(docs, queries)
        for model in e.MODELS:
            for side, n in [("docs", len(docs)), ("queries", len(queries))]:
                mat = cache[f"{model}_{side}"]
                assert mat.dtype == np.float32 and mat.shape == (n, 384)
                np.testing.assert_allclose(np.linalg.norm(mat, axis=1), 1.0, atol=1e-6)
