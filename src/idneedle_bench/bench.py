"""Glue between inputs, scores and the terminal card."""

import hashlib
from pathlib import Path

import numpy as np

from .corpus import DATA, Row, load
from .encode import MODELS, encode, fingerprint
from .metrics import REFERENCE, measure
from .rank import rank

BUNDLES = ("seeded", "esci")
TITLES = {"seeded": "Seeded catalog", "esci": "Constructed confusers on real ESCI titles"}


def cached(path: Path, docs: list[str], texts: list[str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    with np.load(path, allow_pickle=False) as data:
        if data["input_sha256"].item() != fingerprint(docs, texts):
            raise ValueError(f"{path}: stale cache (catalog/query text or row order changed)")
        vectors = {}
        for model in MODELS:
            a, b = data[model + "_docs"], data[model + "_queries"]
            if (
                a.ndim != 2
                or b.ndim != 2
                or a.shape[0] != len(docs)
                or b.shape[0] != len(texts)
                or not a.shape[1]
                or a.shape[1] != b.shape[1]
                or not np.isfinite(a).all()
                or not np.isfinite(b).all()
            ):
                raise ValueError(f"{path}: invalid matrix for {model}")
            vectors[model] = (a, b)
    return vectors


def examples(catalog: list[Row], queries: list[Row], ranks: dict[str, list[list[int]]]) -> dict:
    by_id = {d["id"]: d for d in catalog}

    def first(method: str, i: int) -> str | None:
        hits = ranks[method][i]
        return catalog[hits[0]]["id"] if len(hits) else None

    def example(q: Row, i: int, methods: tuple[str, ...]) -> dict:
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


def evaluate(catalog: Path, queries: Path, cache: Path | None, model_dir: Path, reps: int = 0) -> dict:
    rows, qs = load(catalog, queries)
    docs = [r["id"] + " " + r["description"] for r in rows]
    texts = [q["text"] for q in qs]
    vecs = cached(cache, docs, texts) if cache else encode(docs, texts, model_dir)
    ranks = rank(rows, texts, vecs)
    result = measure(rows, qs, ranks, reps)
    result["input_sha256"] = fingerprint(docs, texts)
    files = {"catalog": catalog, "queries": queries}
    if cache is not None:
        files["vectors"] = cache
    result["file_sha256"] = {}
    for key, path in files.items():
        with path.open("rb") as handle:
            result["file_sha256"][key] = hashlib.file_digest(handle, "sha256").hexdigest()
    result["examples"] = examples(rows, qs, ranks)
    return result


def bundled(reps: int = 0) -> dict:
    results = {}
    for name in BUNDLES:
        p = DATA / name
        results[name] = evaluate(p / "catalog.csv", p / "queries.jsonl", p / "vectors.npz", p, reps)
    return results


def grid(result: dict, title: str) -> str:
    classes = result["classes"]
    names = next(iter(classes.values()))["methods"]
    annotated_ids = any(k.startswith("id_") for k in classes)
    selected = "id_recoverable" if annotated_ids else "identifier"
    id_label = "recoverable ID" if annotated_ids else "all ID"
    columns = [(selected, "wrong@1", "ID wrong@1"), (selected, "hit@1", "ID hit@1")]
    if "qualifier_lexical" in classes or "qualifier_paraphrase" in classes:
        columns += [("qualifier_lexical", "hit@1", "lex hit@1"), ("qualifier_paraphrase", "hit@1", "para hit@1")]
    else:
        columns.append(("qualifier", "hit@1", "qual hit@1"))
    columns += [("description", "hit@1", "desc hit@1")]
    for key, label in [("id_ocr_collision", "OCR wrong@1"), ("id_separator_family", "sep wrong@1")]:
        if key in classes:
            columns.append((key, "wrong@1", label))

    def n(key: str) -> int:
        return classes.get(key, {}).get("queries", 0)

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


def demo_text(data: dict) -> str:
    grids = [grid(res, TITLES.get(name, name)) for name, res in data.items()]
    exemplars = next(iter(data.values()))["examples"]
    pairs = []
    for kind, e in exemplars.items():
        outputs = " | ".join(f"{name}: {item or '(none)'}" for name, item in e["first"].items())
        label = f"paraphrase ({REFERENCE} miss, exact+rerank hit)" if kind == "paraphrase" else kind
        pairs.append(f"{label}: {e['query']!r} (target {e['target']})\n  {outputs}")
    return "\n\n".join(grids + (["Examples (first eligible in file order):\n" + "\n".join(pairs)] if pairs else []))
