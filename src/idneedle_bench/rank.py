"""Retrievers of the benchmark: one entry point, :func:`rank`.

Every retriever ranks the same documents (``id + " " + description`` of each catalog row) for the same query texts
and returns, per query, the ordered catalog row indices it would show. The rules shared by all of them are written up
in ``docs/retrievers.md``; the short form:

* **Genuine matches only.** Lexical retrievers return documents that share at least one indexed unit with the query
  (score above zero), never a zero-score tail. Dense retrievers score every document, so they always return ``k``.
  The exact column returns only lookup hits and abstains (empty list) otherwise.
* **Depth.** Each list holds ``min(k, number of genuine matches)`` unique indices; ``k`` defaults to 10.
* **Ties.** Scores are rounded to a fixed precision, then ties are broken by a neutral key: the SHA-256 of the
  item ID. The order never depends on the row order of the catalog and does not favour any naming pattern
  (a lexical ID order would systematically put ``AX-104-8`` before ``AX-104-B``).
* **No labels.** Nothing here sees which item is correct.
"""

from __future__ import annotations

import hashlib
import math
import re
import sqlite3
from collections import Counter
from collections.abc import Mapping, Sequence

import numpy as np

__all__ = [
    "BASE_RETRIEVERS",
    "DEFAULT_K",
    "RRF_DEPTH",
    "RRF_K",
    "normalize_id",
    "rank",
    "retriever_names",
]

DEFAULT_K = 10
RRF_K = 60  # the constant of Cormack et al. (2009), also the default of most engines
RRF_DEPTH = 100  # how deep each component list goes into the fusion (at least k)
NGRAM_RANGE = (3, 5)

# Scores are rounded to significant digits before ordering so that float noise cannot decide a tie. Relative, not
# absolute: FTS5 clamps the IDF of a term found in more than half of the documents to 1e-6, so its genuine scores
# can be tiny. Whether a document is a genuine match is decided on the raw score, before rounding.
_SIG_FLOAT32 = 6  # dense cosine, bm25s
_SIG_FLOAT64 = 10  # FTS5 bm25, n-gram cosine, RRF

BASE_RETRIEVERS = ("fts5", "bm25s", "ngram")
_VECTOR_RETRIEVERS = ("rrf", "exact+rerank")
_RESERVED = (*BASE_RETRIEVERS, *_VECTOR_RETRIEVERS, "exact")

# Alphanumeric runs, the same token rule as SQLite's unicode61 tokenizer: underscore and punctuation separate.
_TOKEN = re.compile(r"[^\W_]+")


# ---------------------------------------------------------------------------------------------------------------------
# Public helpers


def normalize_id(text: str) -> str:
    """Normalised identifier: case-folded alphanumerics with every separator removed (``ax 104-8`` -> ``ax1048``).

    Leading zeros and OCR look-alikes (``O``/``0``) are kept: folding them would merge distinct catalog items.
    """
    return "".join(_TOKEN.findall(text.casefold()))


def retriever_names(vector_keys: Sequence[str]) -> list[str]:
    """Output keys of :func:`rank` for the given dense keys, in output order."""
    names = [*BASE_RETRIEVERS, *vector_keys]
    if vector_keys:
        names.append("rrf")
    names.append("exact")
    if vector_keys:
        names.append("exact+rerank")
    return names


def rank(
    catalog: list[dict[str, str]],
    texts: list[str],
    vectors: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    k: int = DEFAULT_K,
) -> dict[str, list[list[int]]]:
    """Rank catalog rows for each query text with every retriever.

    Args:
        catalog: rows with ``id`` (unique), ``family`` (the literal identifier stem shared by siblings, may be empty)
            and ``description``. The searchable document of a row is ``id + " " + description``.
        texts: query texts.
        vectors: dense embeddings, ``{short_key: (doc_vectors[len(catalog), d], query_vectors[len(texts), d])}``.
            Each key becomes a dense cosine retriever of that name; the first key is the primary model used by
            ``rrf`` and ``exact+rerank``. With no vectors those two are omitted.
        k: list depth; each list holds ``min(k, genuine matches)`` row indices.

    Returns:
        ``{retriever: [ranked row indices per query]}`` with the keys of :func:`retriever_names`.
    """
    _validate(catalog, texts, vectors, k)
    ids = [row["id"] for row in catalog]
    docs = [f"{row['id']} {row['description']}" for row in catalog]
    tie = _tie_rank(ids)

    # FTS5 is ranked once at fusion depth; its own list is the head of that ranking
    depth = max(k, RRF_DEPTH) if vectors else k
    fts_deep = _rank_fts5(docs, texts, tie, depth)
    out: dict[str, list[list[int]]] = {
        "fts5": [[i for i, _ in row[:k]] for row in fts_deep],
        "bm25s": _rank_bm25s(docs, texts, tie, k),
        "ngram": _rank_ngram(docs, texts, tie, k),
    }

    dense: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for key, (doc_vecs, query_vecs) in vectors.items():
        scores, valid = _cosine(doc_vecs, query_vecs)
        dense[key] = (scores, valid)
        out[key] = _topk_rows(scores, np.broadcast_to(valid[:, None], scores.shape), tie, k)

    if vectors:
        primary = next(iter(vectors))
        scores, valid = dense[primary]
        dense_deep = _topk_rows(scores, np.broadcast_to(valid[:, None], scores.shape), tie, depth)
        out["rrf"] = [
            _rrf([fts_row, [(i, float(scores[q, i])) for i in dense_deep[q]]], tie, k)
            for q, fts_row in enumerate(fts_deep)
        ]

    lookup = _ExactLookup(catalog)
    candidates = [lookup.candidates(text) for text in texts]
    out["exact"] = [_by_key(np.array(c, dtype=np.int64), tie, None, k) for c in candidates]

    if vectors:
        primary = next(iter(vectors))
        scores = dense[primary][0]
        rerank: list[list[int]] = []
        for q, cand in enumerate(candidates):
            if cand:
                rerank.append(_by_key(np.array(cand, dtype=np.int64), tie, scores[q], k))
            else:  # no ID and no family in the query: fall back to the dense retriever alone
                rerank.append(list(out[primary][q]))
        out["exact+rerank"] = rerank

    return {name: out[name] for name in retriever_names(list(vectors))}


# ---------------------------------------------------------------------------------------------------------------------
# Validation and shared ordering


def _validate(
    catalog: list[dict[str, str]],
    texts: list[str],
    vectors: Mapping[str, tuple[np.ndarray, np.ndarray]],
    k: int,
) -> None:
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError(f"k must be a positive integer, got {k!r}")
    seen: set[str] = set()
    for n, row in enumerate(catalog):
        for field in ("id", "family", "description"):
            if not isinstance(row.get(field), str):
                raise ValueError(f"catalog row {n}: field {field!r} must be a string")
        if not row["id"].strip():
            raise ValueError(f"catalog row {n}: empty id")
        if row["id"] in seen:
            raise ValueError(f"catalog row {n}: duplicate id {row['id']!r}")
        seen.add(row["id"])
    for n, text in enumerate(texts):
        if not isinstance(text, str):
            raise ValueError(f"query {n} must be a string")
    for key, pair in vectors.items():
        if key in _RESERVED:
            raise ValueError(f"vector key {key!r} collides with a built-in retriever name")
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise ValueError(f"vectors[{key!r}] must be a (doc_vectors, query_vectors) tuple")
        doc_vecs, query_vecs = (np.asarray(a) for a in pair)
        if doc_vecs.ndim != 2 or query_vecs.ndim != 2:
            raise ValueError(f"vectors[{key!r}]: both arrays must be 2-D")
        if doc_vecs.shape[0] != len(catalog) or query_vecs.shape[0] != len(texts):
            raise ValueError(
                f"vectors[{key!r}]: shapes {doc_vecs.shape} and {query_vecs.shape} do not match "
                f"{len(catalog)} documents and {len(texts)} queries"
            )
        if doc_vecs.shape[1] != query_vecs.shape[1]:
            raise ValueError(f"vectors[{key!r}]: document and query dimensions differ")
        if not (np.isfinite(doc_vecs).all() and np.isfinite(query_vecs).all()):
            raise ValueError(f"vectors[{key!r}]: non-finite values")


def _tie_rank(ids: Sequence[str]) -> np.ndarray:
    """Position of each row in the neutral tie order (SHA-256 of the ID, then the ID)."""
    order = sorted(range(len(ids)), key=lambda i: (hashlib.sha256(ids[i].encode("utf-8")).digest(), ids[i]))
    tie = np.empty(len(ids), dtype=np.int64)
    tie[order] = np.arange(len(ids), dtype=np.int64)
    return tie


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.casefold())


def _unique(tokens: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(tokens))


def _round_sig(values: np.ndarray, sig: int) -> np.ndarray:
    """Round to ``sig`` significant digits (zeros stay zero)."""
    values = np.asarray(values, dtype=np.float64)
    magnitude = np.floor(np.log10(np.abs(values), out=np.zeros_like(values), where=values != 0))
    scale = 10.0 ** (sig - 1 - magnitude)
    return np.round(values * scale) / scale


def _order_scored(scores: Mapping[int, float], tie: np.ndarray, k: int, sig: int) -> list[tuple[int, float]]:
    """(index, rounded score) for raw scores above zero, best first, ties broken by the neutral key."""
    idx = np.array([i for i, s in scores.items() if s > 0], dtype=np.int64)
    if idx.size == 0:
        return []
    rounded = _round_sig(np.array([scores[i] for i in idx.tolist()]), sig)
    order = np.lexsort((tie[idx], -rounded))[:k]
    return [(int(idx[o]), float(rounded[o])) for o in order]


def _by_key(idx: np.ndarray, tie: np.ndarray, score_row: np.ndarray | None, k: int) -> list[int]:
    """Order the given indices by score descending (if any), then by the neutral key; first ``k``."""
    keys = (tie[idx],) if score_row is None else (tie[idx], -score_row[idx])
    return [int(i) for i in idx[np.lexsort(keys)][:k]]


def _topk_rows(scores: np.ndarray, keep: np.ndarray, tie: np.ndarray, k: int) -> list[list[int]]:
    """Per row: the indices where ``keep`` holds, by score descending, then by the neutral key."""
    result: list[list[int]] = []
    for row, mask in zip(scores, keep, strict=True):
        idx = np.flatnonzero(mask)
        if idx.size > k:
            # every index tied with the k-th best score stays a candidate, so the cut never depends on row order
            kth = np.partition(row[idx], idx.size - k)[idx.size - k]
            idx = idx[row[idx] >= kth]
        order = np.lexsort((tie[idx], -row[idx]))
        result.append(idx[order][:k].tolist())
    return result


# ---------------------------------------------------------------------------------------------------------------------
# Lexical retrievers


def _fts5_match(text: str) -> str | None:
    """OR of quoted query terms: BM25 semantics instead of FTS5's implicit AND, and no query-syntax injection."""
    terms = _unique(_tokens(text))
    if not terms:
        return None
    return " OR ".join('"' + t.replace('"', '""') + '"' for t in terms)


def _rank_fts5(docs: Sequence[str], texts: Sequence[str], tie: np.ndarray, k: int) -> list[list[tuple[int, float]]]:
    """SQLite FTS5 with its built-in ``bm25()`` (k1=1.2, b=0.75), ``unicode61`` tokenizer; (index, score) pairs."""
    con = sqlite3.connect(":memory:")
    try:
        con.execute("CREATE VIRTUAL TABLE docs USING fts5(body, tokenize='unicode61')")
        con.executemany("INSERT INTO docs(rowid, body) VALUES (?, ?)", ((i, d) for i, d in enumerate(docs)))
        results: list[list[tuple[int, float]]] = []
        memo: dict[str, list[tuple[int, float]]] = {}
        for text in texts:
            if text in memo:
                results.append(memo[text])
                continue
            match = _fts5_match(text)
            scores: dict[int, float] = {}
            if match is not None:
                # bm25() is lower-is-better; negate it so that higher is better everywhere
                for rowid, score in con.execute("SELECT rowid, -bm25(docs) FROM docs WHERE docs MATCH ?", (match,)):
                    scores[int(rowid)] = float(score)
            memo[text] = _order_scored(scores, tie, k, _SIG_FLOAT64)
            results.append(memo[text])
        return results
    finally:
        con.close()


def _rank_bm25s(docs: Sequence[str], texts: Sequence[str], tie: np.ndarray, k: int) -> list[list[int]]:
    """bm25s, Lucene variant (k1=1.5, b=0.75), on the same tokens as FTS5 (single characters kept, no stemming)."""
    import bm25s  # imported lazily: the CLI starts without it

    retriever = bm25s.BM25(method="lucene")
    retriever.index([_tokens(d) for d in docs], show_progress=False)
    vocab = retriever.vocab_dict
    results: list[list[int]] = []
    for text in texts:
        terms = [t for t in _unique(_tokens(text)) if t in vocab and t != ""]
        if not terms:
            results.append([])
            continue
        raw = retriever.get_scores(terms)
        results.append(_topk_rows(_round_sig(raw, _SIG_FLOAT32)[None, :], (raw > 0)[None, :], tie, k)[0])
    return results


def _char_wb_ngrams(text: str, lo: int = NGRAM_RANGE[0], hi: int = NGRAM_RANGE[1]) -> list[str]:
    """Character n-grams inside space-padded words, as scikit-learn's ``analyzer='char_wb'`` builds them."""
    grams: list[str] = []
    for word in text.casefold().split():
        padded = f" {word} "
        length = len(padded)
        for n in range(lo, hi + 1):
            offset = 0
            grams.append(padded[offset : offset + n])
            while offset + n < length:
                offset += 1
                grams.append(padded[offset : offset + n])
            if offset == 0:  # the word is shorter than n: counted once
                break
    return grams


def _tfidf_rows(grams: list[str], vocab: Mapping[str, int], idf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sparse L2-normalised TF-IDF row (sublinear tf), features sorted by id."""
    counts = Counter(g for g in grams if g in vocab)
    if not counts:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    pairs = sorted((vocab[g], c) for g, c in counts.items())
    feats = np.array([f for f, _ in pairs], dtype=np.int64)
    weights = np.array([1.0 + math.log(c) for _, c in pairs]) * idf[feats]
    return feats, weights / np.linalg.norm(weights)


def _rank_ngram(docs: Sequence[str], texts: Sequence[str], tie: np.ndarray, k: int) -> list[list[int]]:
    """Character 3-5-gram TF-IDF cosine (sublinear tf, smooth idf, L2): scikit-learn's defaults, in numpy."""
    n_docs = len(docs)
    doc_grams = [_char_wb_ngrams(d) for d in docs]
    df = Counter(g for grams in doc_grams for g in set(grams))
    vocab = {g: i for i, g in enumerate(sorted(df))}  # sorted: feature ids do not depend on row order
    idf = np.zeros(len(vocab))
    for g, i in vocab.items():
        idf[i] = math.log((1 + n_docs) / (1 + df[g])) + 1.0

    # inverted index: feature -> (doc indices, weights)
    postings: list[list[tuple[int, float]]] = [[] for _ in vocab]
    for d, grams in enumerate(doc_grams):
        feats, weights = _tfidf_rows(grams, vocab, idf)
        for f, w in zip(feats.tolist(), weights.tolist(), strict=True):
            postings[f].append((d, w))
    post_docs = [np.array([d for d, _ in p], dtype=np.int64) for p in postings]
    post_vals = [np.array([w for _, w in p], dtype=np.float64) for p in postings]

    results: list[list[int]] = []
    for text in texts:
        feats, weights = _tfidf_rows(_char_wb_ngrams(text), vocab, idf)
        if feats.size == 0:
            results.append([])
            continue
        idx = np.concatenate([post_docs[f] for f in feats])
        vals = np.concatenate([post_vals[f] * w for f, w in zip(feats.tolist(), weights.tolist(), strict=True)])
        raw = np.bincount(idx, weights=vals, minlength=n_docs)
        results.append(_topk_rows(_round_sig(raw, _SIG_FLOAT64)[None, :], (raw > 0)[None, :], tie, k)[0])
    return results


# ---------------------------------------------------------------------------------------------------------------------
# Dense retrievers and fusion


def _cosine(doc_vecs: np.ndarray, query_vecs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rounded cosine matrix [queries, docs]; a zero document vector scores 0, a zero query vector is invalid."""
    # Accumulate float32 archive rows in float64 before applying the common tie policy.
    # This avoids letting platform-specific float32 BLAS kernels reorder near-equal cosines.
    docs = np.asarray(doc_vecs, dtype=np.float64)
    queries = np.asarray(query_vecs, dtype=np.float64)
    doc_norm = np.linalg.norm(docs, axis=1, keepdims=True)
    query_norm = np.linalg.norm(queries, axis=1, keepdims=True)
    docs = np.divide(docs, doc_norm, out=np.zeros_like(docs), where=doc_norm > 0)
    queries = np.divide(queries, query_norm, out=np.zeros_like(queries), where=query_norm > 0)
    return _round_sig(queries @ docs.T, _SIG_FLOAT32), query_norm[:, 0] > 0


def _competition_ranks(scored: Sequence[tuple[int, float]]) -> dict[int, int]:
    """1-based ranks where tied scores share the best rank (1, 2, 2, 4): a tie gives equal fused credit."""
    ranks: dict[int, int] = {}
    prev: float | None = None
    current = 0
    for pos, (i, s) in enumerate(scored, start=1):
        if s != prev:
            current, prev = pos, s
        ranks[i] = current
    return ranks


def _rrf(lists: Sequence[Sequence[tuple[int, float]]], tie: np.ndarray, k: int) -> list[int]:
    """Reciprocal rank fusion with equal weights: score(d) = sum over lists of 1 / (RRF_K + rank)."""
    fused: dict[int, float] = {}
    for scored in lists:
        for i, r in _competition_ranks(scored).items():
            fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + r)
    return [i for i, _ in _order_scored(fused, tie, k, _SIG_FLOAT64)]


# ---------------------------------------------------------------------------------------------------------------------
# Exact identifier column


class _ExactLookup:
    """Normalised lookup of full IDs and family stems as token-aligned spans of the query.

    A key matches only a run of whole query tokens whose concatenation equals it, so ``AX-10`` never matches inside
    ``AX-104-8`` and ``AX-104`` never matches inside ``XAX-104`` or ``AX1045``. Overlapping matches are resolved
    longest first (``AX-104-8-EU`` beats ``AX-104-8``); at equal length an ID beats a family, then the leftmost wins.
    If any selected span is an ID, the candidates are the rows with those IDs; otherwise the rows of the matched
    families; otherwise none (abstain). Several rows can share one normalised ID (``AX-1048`` and ``AX-104-8``):
    all of them are candidates and the caller orders them.
    """

    def __init__(self, catalog: Sequence[Mapping[str, str]]) -> None:
        self.ids: dict[str, list[int]] = {}
        self.families: dict[str, list[int]] = {}
        for i, row in enumerate(catalog):
            key = normalize_id(row["id"])
            if key:
                self.ids.setdefault(key, []).append(i)
            fam = normalize_id(row["family"])
            if fam:
                self.families.setdefault(fam, []).append(i)
        self.max_len = max((len(key) for key in (*self.ids, *self.families)), default=0)

    def spans(self, text: str) -> list[tuple[int, int, str, str]]:
        """Selected matches as ``(start_token, end_token, kind, key)``, kind ``"id"`` or ``"family"``."""
        tokens = _tokens(text)
        found: list[tuple[int, int, str, str]] = []
        for start in range(len(tokens)):
            joined = ""
            for end in range(start + 1, len(tokens) + 1):
                joined += tokens[end - 1]
                if len(joined) > self.max_len:
                    break
                if joined in self.ids:
                    found.append((start, end, "id", joined))
                elif joined in self.families:
                    found.append((start, end, "family", joined))
        # longest key first, then ID before family, then leftmost
        found.sort(key=lambda m: (-len(m[3]), m[2] != "id", m[0]))
        taken = [False] * len(tokens)
        selected: list[tuple[int, int, str, str]] = []
        for m in found:
            if not any(taken[m[0] : m[1]]):
                selected.append(m)
                for t in range(m[0], m[1]):
                    taken[t] = True
        return sorted(selected, key=lambda m: m[0])

    def candidates(self, text: str) -> list[int]:
        selected = self.spans(text)
        id_hits = [i for _, _, kind, key in selected if kind == "id" for i in self.ids[key]]
        if id_hits:
            return list(dict.fromkeys(id_hits))
        return list(dict.fromkeys(i for _, _, kind, key in selected if kind == "family" for i in self.families[key]))
