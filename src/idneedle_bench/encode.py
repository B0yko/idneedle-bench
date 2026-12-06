"""CPU embedding generation (optional); importing the cache contract only needs NumPy."""

import argparse
import csv
import hashlib
import json
import shutil
import tempfile
import urllib.request
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np

MODELS = ("minilm", "bge")
DEFAULT_CACHE = Path.home() / ".cache" / "idneedle-bench" / "models"
_FLOOR = 3 * 1024**3
_DIM = 384


@dataclass(frozen=True)
class _File:
    path: str
    size: int
    sha256: str


@dataclass(frozen=True)
class _Model:
    repo: str
    revision: str
    tokenizer: _File
    graph: _File
    max_tokens: int
    query_prefix: str = ""


_SPECS = {
    "minilm": _Model(
        "sentence-transformers/all-MiniLM-L6-v2",
        "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        _File("tokenizer.json", 466247, "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"),
        _File(
            "onnx/model_qint8_arm64.onnx", 23026053, "4278337fd0ff3c68bfb6291042cad8ab363e1d9fbc43dcb499fe91c871902474"
        ),
        256,
    ),
    "bge": _Model(
        "BAAI/bge-small-en-v1.5",
        "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
        _File("tokenizer.json", 711396, "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"),
        _File("onnx/model.onnx", 133093490, "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35"),
        512,
        "Represent this sentence for searching relevant passages: ",
    ),
}


def fingerprint(documents: list[str], queries: list[str]) -> str:
    """SHA-256 of compact UTF-8 JSON [documents, queries], including row order."""
    payload = json.dumps([documents, queries], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@contextmanager
def _atomic(path: Path) -> Iterator[BinaryIO]:
    partial = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            partial = Path(handle.name)
            yield handle
        partial.replace(path)
    finally:
        if partial is not None:
            partial.unlink(missing_ok=True)


def _asset(directory: Path, model: _Model, asset: _File) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / Path(asset.path).name
    if path.exists():
        with path.open("rb") as handle:
            if path.stat().st_size == asset.size and hashlib.file_digest(handle, "sha256").hexdigest() == asset.sha256:
                return path
        raise ValueError(f"SHA-256 or size mismatch for cached {path}; remove that file and retry")
    if shutil.disk_usage(directory).free < _FLOOR + asset.size:
        raise OSError(f"Not enough space to fetch {path.name} and leave 3 GiB free")
    url = f"https://huggingface.co/{model.repo}/resolve/{model.revision}/{asset.path}"
    with urllib.request.urlopen(url, timeout=60) as source, _atomic(path) as output:
        digest = hashlib.sha256()
        size = 0
        while block := source.read(1024 * 1024):
            size += len(block)
            if size > asset.size:
                raise ValueError(f"Oversize download: {url}")
            output.write(block)
            digest.update(block)
        if size != asset.size or digest.hexdigest() != asset.sha256:
            raise ValueError(f"SHA-256 or size mismatch for {url}")
    return path


def _pool(hidden: np.ndarray, name: str) -> np.ndarray:
    # Each call holds one unpadded sentence, including special tokens.
    row = hidden[0].mean(axis=0) if name == "minilm" else hidden[0, 0]
    norm = np.linalg.norm(row)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError(f"Invalid {name} embedding")
    return row / norm


def encode(documents: list[str], queries: list[str], cache_dir: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return normalized float32 (document rows, query rows) for each baseline."""
    try:
        import onnxruntime as ort
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise RuntimeError("Regeneration needs the optional encoder dependencies; see docs/models.md") from exc

    result = {}
    options = ort.SessionOptions()
    options.inter_op_num_threads = 1
    options.intra_op_num_threads = 2
    for name in MODELS:
        model = _SPECS[name]
        directory = cache_dir / name / model.revision
        tokenizer = Tokenizer.from_file(str(_asset(directory, model, model.tokenizer)))
        tokenizer.no_padding()
        tokenizer.enable_truncation(max_length=model.max_tokens)
        session = ort.InferenceSession(
            str(_asset(directory, model, model.graph)), options, providers=["CPUExecutionProvider"]
        )
        matrices = []
        for texts, prefix in ((documents, ""), (queries, model.query_prefix)):
            rows = np.empty((len(texts), _DIM), dtype=np.float32)
            for i, text in enumerate(texts):
                tokens = tokenizer.encode(prefix + text)
                inputs = {
                    k: np.asarray([v], dtype=np.int64)
                    for k, v in (
                        ("input_ids", tokens.ids),
                        ("attention_mask", tokens.attention_mask),
                        ("token_type_ids", tokens.type_ids),
                    )
                }
                (hidden,) = session.run(["last_hidden_state"], inputs)
                rows[i] = _pool(hidden, name)
            matrices.append(rows)
        result[name] = (matrices[0], matrices[1])
    return result


def regenerate(dataset: Path, cache_dir: Path) -> Path:
    """Write vectors.npz alongside a catalog.csv and queries.jsonl pair."""
    with (dataset / "catalog.csv").open(encoding="utf-8-sig", newline="") as handle:
        documents = [row["id"] + " " + row["description"] for row in csv.DictReader(handle, strict=True)]
    with (dataset / "queries.jsonl").open(encoding="utf-8-sig") as handle:
        queries = [json.loads(line)["text"] for line in handle if line.strip()]
    if not documents or not queries:
        raise ValueError(f"{dataset}: catalog and queries must both be nonempty")
    arrays = {"input_sha256": np.array(fingerprint(documents, queries))}
    for key, (docs, qs) in encode(documents, queries, cache_dir).items():
        arrays[f"{key}_docs"], arrays[f"{key}_queries"] = docs, qs
    destination = dataset / "vectors.npz"
    # Allow for incompressible DEFLATE data, array headers and the ZIP directory.
    raw_size = sum(array.nbytes for array in arrays.values())
    if shutil.disk_usage(dataset).free < _FLOOR + raw_size + raw_size // 100 + 65536:
        raise OSError(f"Not enough space to write {destination} and leave 3 GiB free")
    with _atomic(destination) as output:
        np.savez_compressed(output, **arrays)
    return destination


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Regenerate two pinned CPU embedding baselines.")
    parser.add_argument("datasets", type=Path, nargs="*", help="dataset directories (default: bundled seeded and esci)")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE, help="directory for verified model artifacts")
    args = parser.parse_args(argv)
    root = Path(__file__).parent / "data"
    try:
        for dataset in args.datasets or [root / "seeded", root / "esci"]:
            print(regenerate(dataset, args.cache_dir))
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.exit(1, f"Regeneration failed: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
