"""Glue between inputs, scores and the terminal card."""

import hashlib
import zlib
from pathlib import Path
from typing import Any
from zipfile import BadZipFile, ZipFile

import numpy as np

from .corpus import DATA, Row, load
from .encode import DIM, MODELS, encode, fingerprint
from .metrics import REFERENCE, measure
from .rank import rank

BUNDLES = ("seeded", "esci")
TITLES = {"seeded": "Seeded catalog", "esci": "Constructed confusers on real ESCI titles"}


def cached(path: Path, docs: list[str], texts: list[str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    # NPZ lookup otherwise silently takes the last of two identically named entries.
    sizes = {
        f"{m}_{side}.npy": n * DIM * 4 for m in MODELS for side, n in (("docs", len(docs)), ("queries", len(texts)))
    }
    sizes["input_sha256.npy"] = 64 * 4
    try:
        with path.open("rb") as source, ZipFile(source) as bundle:
            members = bundle.infolist()
            if len({member.filename for member in members}) != len(members):
                raise ValueError("duplicate vector archive member")
            for member in members:
                if member.filename not in sizes or member.file_size > sizes[member.filename] + 10_000:
                    raise ValueError(f"unexpected or oversized member: {member.filename}")
            source.seek(0)
            with np.load(source, allow_pickle=False) as archive:
                digest = np.asarray(archive["input_sha256"])
                if digest.shape != () or digest.item() != fingerprint(docs, texts):
                    raise ValueError("stale cache (catalog/query text or row order changed)")
                vectors = {}
                for model in MODELS:
                    a, b = archive[model + "_docs"], archive[model + "_queries"]
                    for matrix, n in ((a, len(docs)), (b, len(texts))):
                        if (
                            not isinstance(matrix, np.ndarray)
                            or matrix.shape != (n, DIM)
                            or matrix.dtype != np.float32
                            or not np.allclose(np.linalg.norm(matrix.astype(np.float64), axis=1), 1, atol=1e-6, rtol=0)
                        ):
                            raise ValueError(f"invalid {model} matrix: expected {n} x {DIM} float32 unit vectors")
                    vectors[model] = (a, b)
                return vectors
    except (ValueError, KeyError, EOFError, BadZipFile, RuntimeError, zlib.error) as exc:
        raise ValueError(f"{path}: {exc}") from exc


def examples(catalog: list[Row], queries: list[Row], ranks: dict[str, list[list[int]]]) -> dict[str, Any]:
    by_id = {d["id"]: d for d in catalog}

    def first(method: str, i: int) -> str | None:
        hits = ranks[method][i]
        return catalog[hits[0]]["id"] if len(hits) else None

    def example(q: Row, i: int, methods: tuple[str, ...]) -> dict[str, Any]:
        return {"query": q["text"], "target": q["target"], "first": {m: first(m, i) for m in methods}}

    result = {}
    for i, q in enumerate(queries):
        gold = q["target"]
        pred = first(MODELS[0], i)
        if (
            q.get("id_bucket") == "recoverable"
            and pred
            and pred != gold
            and first(REFERENCE, i) == gold
            and by_id[pred]["family"] == by_id[gold]["family"]
            and "identifier" not in result
        ):
            result["identifier"] = example(q, i, (MODELS[0], REFERENCE))
        if (
            q.get("qualifier_mode") == "paraphrase"
            and "paraphrase" not in result
            and first(REFERENCE, i) != gold
            and first("exact+rerank", i) == gold
        ):
            result["paraphrase"] = example(q, i, ("ngram", "rrf-minilm", "rrf-bge", REFERENCE, "exact+rerank"))
    return result


def _digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def evaluate(catalog: Path, queries: Path, cache: Path | None, model_dir: Path, reps: int = 0) -> dict[str, Any]:
    files = {"catalog": catalog, "queries": queries}
    if cache is not None:
        files["vectors"] = cache
    digests = {key: _digest(path) for key, path in files.items()}
    rows, qs = load(catalog, queries)
    docs = [r["id"] + " " + r["description"] for r in rows]
    texts = [q["text"] for q in qs]
    vecs = cached(cache, docs, texts) if cache else encode(docs, texts, model_dir)
    ranks = rank(rows, texts, vecs)
    result = measure(rows, qs, ranks, reps)
    result["input_sha256"] = fingerprint(docs, texts)
    for key, path in files.items():
        if digests[key] != _digest(path):
            raise ValueError(f"{path}: input changed during evaluation; retry with stable files")
    result["file_sha256"] = digests
    result["examples"] = examples(rows, qs, ranks)
    return result


def bundled(reps: int = 0) -> dict[str, dict[str, Any]]:
    results = {}
    for name in BUNDLES:
        p = DATA / name
        results[name] = evaluate(p / "catalog.csv", p / "queries.jsonl", p / "vectors.npz", p, reps)
    return results


def grid(result: dict[str, Any], title: str) -> str:
    classes = result["classes"]
    names = next(iter(classes.values()))["methods"]

    def n(key: str) -> int:
        return int(classes.get(key, {}).get("queries", 0))

    # A partially labeled pool must not disappear behind the annotated subset.
    assigned = n("id_recoverable") + n("id_ocr_collision") + n("id_separator_family")
    use_subset = n("id_recoverable") > 0 and assigned == n("identifier")
    selected = "id_recoverable" if use_subset else "identifier"
    id_label = "recoverable ID" if use_subset else "all ID"
    columns = [(selected, "wrong@1", "ID wrong@1"), (selected, "hit@1", "ID hit@1")]
    labeled = n("qualifier_lexical") + n("qualifier_paraphrase")
    if not labeled or labeled < n("qualifier"):
        columns.append(("qualifier", "hit@1", "qual hit@1"))
    if labeled:
        columns += [("qualifier_lexical", "hit@1", "lex hit@1"), ("qualifier_paraphrase", "hit@1", "para hit@1")]
    columns += [("description", "hit@1", "desc hit@1")]
    for key, label in [("id_ocr_collision", "OCR wrong@1"), ("id_separator_family", "sep wrong@1")]:
        if key in classes:
            columns.append((key, "wrong@1", label))

    text = [
        f"{title} | {result['items']} items, {result['families']} families",
        f"ID columns: {n(selected)} {id_label} / {n('identifier')} identifier queries. "
        f"Flagged controls: {n('id_ocr_collision')} OCR collision, {n('id_separator_family')} separator-family.",
        f"Qualifier queries: {n('qualifier')} total ({n('qualifier_lexical')} lexical, {n('qualifier_paraphrase')} paraphrase); "
        f"{n('description')} description-only.",
        f"{'retriever':17} " + " ".join(f"{label:>11}" for _, _, label in columns),
    ]
    for name in names:
        cells = [
            f"{classes[key]['methods'][name][metric]['rate'] * 100:.1f}%" if key in classes else "-"
            for key, metric, _ in columns
        ]
        text.append(f"{name:17} " + " ".join(f"{v:>11}" for v in cells))
    return "\n".join(text)


def demo_text(data: dict[str, dict[str, Any]]) -> str:
    grids = [grid(res, TITLES.get(name, name)) for name, res in data.items()]
    exemplars = next(iter(data.values()))["examples"]
    pairs = []
    for kind, e in exemplars.items():
        outputs = " | ".join(f"{name}: {item or '(none)'}" for name, item in e["first"].items())
        label = f"paraphrase ({REFERENCE} miss, exact+rerank hit)" if kind == "paraphrase" else kind
        pairs.append(f"{label}: {e['query']!r} (target {e['target']})\n  {outputs}")
    return "\n\n".join(grids + (["Examples (first eligible in file order):\n" + "\n".join(pairs)] if pairs else []))
