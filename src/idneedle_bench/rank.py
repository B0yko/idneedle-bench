"""Retrievers of the benchmark: one entry point, :func:`rank`.

Every retriever ranks the same documents (``id + " " + description`` of each catalog row) for the same query texts
and returns, per query, the ordered catalog row indices it would show. The rules shared by all of them are written up
in ``docs/retrievers.md``; the short form:

* **Genuine matches only.** Lexical retrievers return documents that share at least one indexed unit with the query
  (score above zero), never a zero-score tail. Dense retrievers score every document, so they always return ``k``.
  The exact columns return only lookup hits and abstain (empty list) otherwise.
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
from dataclasses import dataclass

import numpy as np

__all__ = [
    "BASE_RETRIEVERS",
    "DEFAULT_K",
    "EXACT_RETRIEVERS",
    "RERANK",
    "RRF_DEPTH",
    "RRF_K",
    "RRF_PREFIX",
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

BASE_RETRIEVERS = ("fts5", "fts5+normid", "bm25s", "ngram")
EXACT_RETRIEVERS = ("exact-tiered", "exact-normalised")
RERANK = "exact+rerank"
RRF_PREFIX = "rrf-"
# (output prefix, lexical component); both fusions use the same dense ranking.
_FUSIONS = ((RRF_PREFIX, "fts5"), (RRF_PREFIX + "normid-", "fts5+normid"))
# Built-in names a vector key may not take; the old single-column names stay reserved so they cannot reappear as a
# dense model and be mistaken for the retired columns.
_RESERVED = (*BASE_RETRIEVERS, *EXACT_RETRIEVERS, RERANK, "exact", "rrf")

# Match tiers of the exact columns: lower is shown first.
_LITERAL, _NORMALISED, _FAMILY = 0, 1, 2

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
    seen: set[str] = set()
    for key in vector_keys:
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"vector key {key!r} must be a nonempty string")
        if key in _RESERVED or key.startswith((RRF_PREFIX, "normid-")):
            raise ValueError(f"vector key {key!r} collides with a built-in retriever name")
        if key in seen:
            raise ValueError(f"duplicate vector key {key!r}")
        seen.add(key)
    names = [*BASE_RETRIEVERS, *vector_keys]
    names += [prefix + key for prefix, _ in _FUSIONS for key in vector_keys]
    names += EXACT_RETRIEVERS
    if vector_keys:
        names.append(RERANK)
    return names


def rank(
    catalog: list[dict[str, str]],
    texts: list[str],
    vectors: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    k: int = DEFAULT_K,
    lexical_ties: bool = False,
) -> dict[str, list[list[int]]]:
    """Rank catalog rows for each query text with every retriever.

    Args:
        catalog: rows with ``id`` (unique, not blank), ``family`` (the literal identifier stem shared by siblings,
            not blank; an item without siblings is its own family) and ``description``. The searchable document of a
            row is ``id + " " + description``.
        texts: query texts.
        vectors: dense embeddings, ``{short_key: (doc_vectors[len(catalog), d], query_vectors[len(texts), d])}``.
            Each key gets a dense cosine ranking, ``rrf-<key>`` with plain ``fts5``, and ``rrf-normid-<key>``
            with ``fts5+normid``.
            The first key is the primary model that orders ``exact+rerank``. With no vectors the dense keys, the
            fusions and ``exact+rerank`` are omitted.
        k: list depth; each list holds ``min(k, genuine matches)`` row indices.
        lexical_ties: sensitivity run only. Break equal fused scores by lexical rank before the neutral key.

    Returns:
        ``{retriever: [ranked row indices per query]}`` with the keys of :func:`retriever_names`.
    """
    names = retriever_names(list(vectors))
    _validate(catalog, texts, vectors, k)
    ids = [row["id"] for row in catalog]
    docs = [f"{row['id']} {row['description']}" for row in catalog]
    tie = _tie_rank(ids)

    # Keep both lexical lists at fusion depth; their standalone outputs use only the head.
    depth = max(k, RRF_DEPTH) if vectors else k
    lexical = {
        "fts5": _rank_fts5(docs, texts, tie, depth),
        "fts5+normid": _rank_fts5(docs, texts, tie, depth, ids=ids),
    }
    out = {name: [[i for i, _ in row[:k]] for row in rows] for name, rows in lexical.items()}
    out["bm25s"] = _rank_bm25s(docs, texts, tie, k)
    out["ngram"] = _rank_ngram(docs, texts, tie, k)

    primary = next(iter(vectors), None)
    primary_scores = None
    for key, (doc_vecs, query_vecs) in vectors.items():
        scores, valid = _cosine(doc_vecs, query_vecs)
        if key == primary:
            primary_scores = scores
        dense_deep = _topk_rows(scores, np.broadcast_to(valid[:, None], scores.shape), tie, depth)
        out[key] = [row[:k] for row in dense_deep]
        for prefix, _ in _FUSIONS:
            out[prefix + key] = []
        for q, row in enumerate(dense_deep):
            scored = [(i, float(scores[q, i])) for i in row]
            for prefix, component in _FUSIONS:
                out[prefix + key].append(_rrf([lexical[component][q], scored], tie, k, lexical_ties=lexical_ties))

    lookup = _ExactLookup(catalog)
    matches = [lookup.candidates(text) for text in texts]
    out["exact-tiered"] = [_by_tier(m.rows, m.tiered, tie, None, k) for m in matches]
    out["exact-normalised"] = [_by_tier(m.rows, m.normalised, tie, None, k) for m in matches]

    if primary is not None and primary_scores is not None:
        rerank: list[list[int]] = []
        for q, m in enumerate(matches):
            if m.rows:
                rerank.append(_by_tier(m.rows, m.rerank, tie, primary_scores[q], k))
            else:  # no ID and no family in the query: fall back to the dense retriever alone
                rerank.append(list(out[primary][q]))
        out[RERANK] = rerank

    return {name: out[name] for name in names}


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
        if not row["family"].strip():  # same rule as the loader: an item without siblings is its own family
            raise ValueError(f"catalog row {n}: blank family")
        if row["id"] in seen:
            raise ValueError(f"catalog row {n}: duplicate id {row['id']!r}")
        seen.add(row["id"])
    for n, text in enumerate(texts):
        if not isinstance(text, str):
            raise ValueError(f"query {n} must be a string")
    for key, pair in vectors.items():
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
    return np.asarray(np.round(values * scale) / scale)


def _order_scored(scores: Mapping[int, float], tie: np.ndarray, k: int, sig: int) -> list[tuple[int, float]]:
    """(index, rounded score) for raw scores above zero, best first, ties broken by the neutral key."""
    idx = np.array([i for i, s in scores.items() if s > 0], dtype=np.int64)
    if idx.size == 0:
        return []
    rounded = _round_sig(np.array([scores[i] for i in idx.tolist()]), sig)
    order = np.lexsort((tie[idx], -rounded))[:k]
    return [(int(idx[o]), float(rounded[o])) for o in order]


def _by_tier(
    rows: Sequence[int], tiers: Sequence[int], tie: np.ndarray, score_row: np.ndarray | None, k: int
) -> list[int]:
    """Order rows by match tier, then by score descending (if any), then by the neutral key; first ``k``."""
    idx = np.array(rows, dtype=np.int64)
    if idx.size == 0:
        return []
    tier = np.array(tiers, dtype=np.int64)
    keys = (tie[idx], tier) if score_row is None else (tie[idx], -score_row[idx], tier)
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


def _quote(term: str) -> str:
    return '"' + term.replace('"', '""') + '"'


def _joined_runs(tokens: Sequence[str], max_len: int) -> list[str]:
    """Concatenations of 2 or more adjacent tokens, at most ``max_len`` characters (``ax 104 8`` -> ``ax104`` ...)."""
    runs: list[str] = []
    for start in range(len(tokens)):
        joined = tokens[start]
        for end in range(start + 1, len(tokens)):
            joined += tokens[end]
            if len(joined) > max_len:
                break
            runs.append(joined)
    return runs


def _fts5_match(text: str, normid_len: int | None = None) -> str | None:
    """OR of quoted query terms: BM25 semantics instead of FTS5's implicit AND, and no query-syntax injection.

    With ``normid_len`` (the ``fts5+normid`` variant) the query also carries every run of adjacent tokens joined
    without separators, up to the longest normalised catalog ID, restricted to the ``normid`` column: a joined run
    can match only a normalised ID, never a word of a description.
    """
    tokens = _tokens(text)
    terms = _unique(tokens)
    if not terms:
        return None
    parts = [_quote(t) for t in terms]
    if normid_len is not None:
        single = set(terms)
        parts += ["normid : " + _quote(r) for r in _unique(_joined_runs(tokens, normid_len)) if r not in single]
    return " OR ".join(parts)


def _rank_fts5(
    docs: Sequence[str], texts: Sequence[str], tie: np.ndarray, k: int, *, ids: Sequence[str] | None = None
) -> list[list[tuple[int, float]]]:
    """SQLite FTS5 with its built-in ``bm25()`` (k1=1.2, b=0.75), ``unicode61`` tokenizer; (index, score) pairs.

    With ``ids`` (``fts5+normid``) each row also gets a second column holding its normalised ID as one token, and
    the query adds joined adjacent tokens against that column (see :func:`_fts5_match`).
    """
    # Query tokens are casefolded in Python. unicode61 alone does not expand e.g. ß to ss.
    bodies = (doc.casefold() for doc in docs)
    con = sqlite3.connect(":memory:")
    try:
        if ids is None:
            normid_len = None
            con.execute("CREATE VIRTUAL TABLE docs USING fts5(body, tokenize='unicode61')")
            con.executemany("INSERT INTO docs(rowid, body) VALUES (?, ?)", enumerate(bodies))
        else:
            norm = [normalize_id(i) for i in ids]
            normid_len = max((len(n) for n in norm), default=0)
            con.execute("CREATE VIRTUAL TABLE docs USING fts5(body, normid, tokenize='unicode61')")
            con.executemany(
                "INSERT INTO docs(rowid, body, normid) VALUES (?, ?, ?)",
                ((i, d, n) for i, (d, n) in enumerate(zip(bodies, norm, strict=True))),
            )
        results: list[list[tuple[int, float]]] = []
        memo: dict[str, list[tuple[int, float]]] = {}
        for text in texts:
            if text in memo:
                results.append(memo[text])
                continue
            match = _fts5_match(text, normid_len)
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

    tokens = [_tokens(d) for d in docs]
    if not any(tokens):  # bm25s cannot build an empty vocabulary.
        return [[] for _ in texts]
    retriever = bm25s.BM25(method="lucene")
    retriever.index(tokens, show_progress=False)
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


def _rrf(
    lists: Sequence[Sequence[tuple[int, float]]], tie: np.ndarray, k: int, *, lexical_ties: bool = False
) -> list[int]:
    """Reciprocal rank fusion with equal weights: score(d) = sum over lists of 1 / (RRF_K + rank)."""
    fused: dict[int, float] = {}
    for scored in lists:
        for i, r in _competition_ranks(scored).items():
            fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + r)
    if lexical_ties:
        # Keep the original neutral order for tied lexical scores and missing lexical hits.
        lexical = _competition_ranks(lists[0])
        last = len(lists[0]) + 1
        tie = np.array([lexical.get(i, last) * len(tie) + t for i, t in enumerate(tie)])
    return [i for i, _ in _order_scored(fused, tie, k, _SIG_FLOAT64)]


# ---------------------------------------------------------------------------------------------------------------------
# Exact identifier column


@dataclass(frozen=True)
class _Matches:
    """Candidate rows of one query with their tier in each exact column (lower is shown first)."""

    rows: list[int]
    tiered: list[int]  # exact-tiered: literal ID, then normalised ID, then family rows
    normalised: list[int]  # exact-normalised: normalised ID, then family rows
    rerank: list[int]  # exact+rerank: like tiered, but an attribute query lets the dense model pick a variant


# A selected span carries token positions (to resolve overlap) and its first character
# position in the case-folded query (to test the entire literal, including edge punctuation).
_Span = tuple[int, int, str, str, int]


class _ExactLookup:
    """Identifier lookup of full IDs and family stems as token-aligned spans of the query.

    Spans: a key (a normalised ID or family stem) matches only a run of whole query tokens whose concatenation equals
    it, so ``AX-10`` never matches inside ``AX-104-8`` and ``AX-104`` never matches inside ``XAX-104`` or ``AX1045``.
    Overlapping matches are resolved longest first (``AX-104-8-EU`` beats ``AX-104-8``); at equal length an ID beats a
    family, then the leftmost wins.

    Candidates: if any selected span is an ID, the rows with those IDs; otherwise the rows of the matched families;
    otherwise none (abstain). An ID span whose key is also a family stem (a base item ``6205`` listed next to its
    variants ``6205-2Z``) adds that family's rows too, after the ID rows.

    Tiers, decided per row and the best one kept:

    * literal ID (``exact-tiered`` only): the case-folded query text of the span equals the case-folded ID, so
      ``AX-104 X1`` puts the item ``AX-104 X1`` before its separator sibling ``AX-104-X1``. The literal test runs
      only inside a span already selected on normalised keys, so a literal never matches part of a longer ID;
    * normalised ID: every row whose ID normalises to the span's key (``AX-1048`` and ``AX-104-8``);
    * family: the rows of a family stem.

    ``exact+rerank`` uses the ``exact-tiered`` tiers with one change: when the query has tokens outside its ID and
    family spans (an attribute such as ``with metal shields``), the family rows added to an ID span join that span's
    best tier, so the dense model can choose the variant the attribute asks for. A query that is only the ID keeps
    the base item first.
    """

    def __init__(self, catalog: Sequence[Mapping[str, str]]) -> None:
        self.ids: dict[str, list[int]] = {}
        self.families: dict[str, list[int]] = {}
        self.literals = [row["id"].casefold() for row in catalog]
        self.leading = [m.start() if (m := _TOKEN.search(label)) else 0 for label in self.literals]
        for i, row in enumerate(catalog):
            key = normalize_id(row["id"])
            if key:
                self.ids.setdefault(key, []).append(i)
            fam = normalize_id(row["family"])
            if fam:
                self.families.setdefault(fam, []).append(i)
        self.max_len = max((len(key) for key in (*self.ids, *self.families)), default=0)

    def spans(self, folded: str) -> tuple[list[_Span], bool]:
        """Return selected (start token, end token, kind, key, character offset) spans and token coverage."""
        found_tokens = list(_TOKEN.finditer(folded))
        tokens = [m.group() for m in found_tokens]
        found: list[_Span] = []
        for start in range(len(tokens)):
            joined = ""
            for end in range(start + 1, len(tokens) + 1):
                joined += tokens[end - 1]
                if len(joined) > self.max_len:
                    break
                kind = "id" if joined in self.ids else "family" if joined in self.families else None
                if kind is not None:
                    found.append((start, end, kind, joined, found_tokens[start].start()))
        # longest key first, then ID before family, then leftmost
        found.sort(key=lambda m: (-len(m[3]), m[2] != "id", m[0]))
        taken = [False] * len(tokens)
        selected: list[_Span] = []
        for m in found:
            if not any(taken[m[0] : m[1]]):
                selected.append(m)
                for t in range(m[0], m[1]):
                    taken[t] = True
        return sorted(selected, key=lambda m: m[0]), all(taken)

    def candidates(self, text: str) -> _Matches:
        folded = text.casefold()
        selected, covered = self.spans(folded)
        tiered: dict[int, int] = {}
        normalised: dict[int, int] = {}
        rerank: dict[int, int] = {}

        def put(tiers: dict[int, int], row: int, tier: int) -> None:
            tiers[row] = min(tier, tiers.get(row, tier))

        id_spans = [m for m in selected if m[2] == "id"]
        for _, _, _, key, pos in id_spans:
            # RX, RX# and (RX) share a key. Prefer the longest fully spelled ID at this token span.
            matches = {
                r
                for r in self.ids[key]
                if pos >= self.leading[r] and folded.startswith(self.literals[r], pos - self.leading[r])
            }
            longest = max((len(self.literals[r]) for r in matches), default=0)
            best = _NORMALISED
            for row in self.ids[key]:
                tier = _LITERAL if row in matches and len(self.literals[row]) == longest else _NORMALISED
                best = min(best, tier)
                put(tiered, row, tier)
                put(rerank, row, tier)
                put(normalised, row, _NORMALISED)
            for row in self.families.get(key, []):
                if row in self.ids[key]:
                    continue
                put(tiered, row, _FAMILY)
                put(normalised, row, _FAMILY)
                put(rerank, row, _FAMILY if covered else best)
        if not id_spans:
            for _, _, _, key, _ in selected:
                for row in self.families[key]:
                    for tiers in (tiered, normalised, rerank):
                        put(tiers, row, _FAMILY)
        rows = list(tiered)
        return _Matches(rows, [tiered[r] for r in rows], [normalised[r] for r in rows], [rerank[r] for r in rows])
