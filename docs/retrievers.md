# Retrievers

All retrievers live in [`src/idneedle_bench/rank.py`](../src/idneedle_bench/rank.py) behind one function:

```python
rank(catalog, texts, vectors, *, k=10) -> dict[str, list[list[int]]]
```

- `catalog`: rows with `id` (unique, not blank), `family` (the literal identifier stem shared by siblings, e.g.
  `AX-104` for `AX-104-8` and `AX-104-B`; not blank: an item without siblings is its own family) and `description`.
  `rank` rejects a blank `id` or `family` with the same rule as the CSV loader (`corpus.load`).
- `texts`: the query strings.
- `vectors`: `{short_key: (doc_vectors, query_vectors)}`, one entry per embedding model, rows aligned with `catalog`
  and `texts`. Each key gets two fusions; the first key is the **primary** model of `exact+rerank`.
- Result: per retriever, per query, the catalog row indices it would show, best first.

No retriever sees which item is correct. The searchable document of a row is `id + " " + description`; the family
field is used only by the exact columns.

## The retrievers

| Key | What it is | Library |
|---|---|---|
| `fts5` | BM25 from SQLite's FTS5 extension, `bm25()` ranking function, `unicode61` tokenizer | Python's `sqlite3` |
| `fts5+normid` | `fts5` plus the normalised ID as one extra indexed token, queried with joined adjacent tokens | Python's `sqlite3` |
| `bm25s` | BM25, Lucene variant, on the same tokens as `fts5` | `bm25s` |
| `ngram` | Character 3-5-gram TF-IDF, cosine | numpy (written here) |
| *each vector key* | Dense cosine similarity of the given embeddings, e.g. `minilm`, `bge` | numpy |
| `rrf-<key>` | Reciprocal rank fusion of `fts5` and one dense model, equal weights: `rrf-minilm`, `rrf-bge` | numpy |
| `rrf-normid-<key>` | Same fusion with `fts5+normid` in place of `fts5`, e.g. `rrf-normid-minilm` | numpy |
| `exact-tiered` | Identifier lookup: literal (case-folded) ID first, then normalised ID, then family, else abstain | Python |
| `exact-normalised` | The same lookup without the literal tier: normalised ID, then family, else abstain | Python |
| `exact+rerank` | The `exact-tiered` candidates, tier first, then the primary dense model; dense alone on abstention | numpy |

Output order: `fts5`, `fts5+normid`, `bm25s`, `ngram`, the dense keys, all `rrf-<key>` rows, all `rrf-normid-<key>`
rows, `exact-tiered`, `exact-normalised`, `exact+rerank`. Each group follows the input model order. Without vectors,
the dense keys, the fusions and `exact+rerank` are left out. A vector key may not reuse a built-in name, take the
retired names `exact` or `rrf`, or start with `rrf-` or `normid-`. For example, `normid-mini` is reserved: its plain
fusion would be indistinguishable from the normalised-ID fusion for `mini`.

**Which exact column is the reference.** `exact-tiered` is the exact column of record: the README finding names it
and the paired bootstrap uses it as the reference (`REFERENCE` in `src/idneedle_bench/metrics.py`). It is the setup a
practitioner would ship: match the ID as typed, fall back to a separator-insensitive key. `exact-normalised` stays
as the ablation that shows what the literal tier is worth.

### `fts5`

- Index: an in-memory FTS5 table. Both the document and query go through Python case folding first (so `ß` becomes `ss` on both sides). With `tokenize='unicode61'`, letters and digits are token characters and everything
  else (hyphens, spaces, slashes, underscores) separates tokens. `AX-104-8` is indexed as `ax`, `104`, `8`.
- Query: the query's tokens, deduplicated, each quoted and joined with `OR`. Quoting stops query syntax
  (`NEAR`, `AND`, column filters) in user text from being parsed; `OR` gives BM25's "any term" semantics instead of
  FTS5's default implicit `AND`.
- Scoring: FTS5's built-in BM25, `k1 = 1.2`, `b = 0.75`, hard-coded by SQLite
  ([fts5.html, section 5.1.1](https://www.sqlite.org/fts5.html#the_bm25_function), read 2026-12-06). SQLite returns
  lower-is-better scores; they are negated.
- Watch out: FTS5 sets the IDF of a term found in more than half of the rows to `1e-6`
  ([`fts5_aux.c`, `if( idf<=0.0 ) idf = 1e-6;`](https://github.com/sqlite/sqlite/blob/398900625d8889f9335482267b507805369b75a9/ext/fts5/fts5_aux.c),
  read 2026-12-06). In a catalog where most items share a prefix such as `ax`, that token carries almost no weight.
  This is FTS5's real behaviour and the benchmark keeps it. Such scores are tiny but genuine, so ties are decided on
  relative precision (see below), and a match never drops out because its score is small.

### `fts5+normid`: BM25 with a normalised-ID field

The standard practitioner fix for identifiers that BM25 tokenizes apart: index the normalised ID as one more token
and let the query try its tokens joined.

- Index: the same FTS5 table with a second column, `normid`, holding `normalize_id(id)` as a single token
  (`AX-104-8` -> `ax1048`). Only the item's own ID is added, which is already part of its searchable document; the
  `family` field is not indexed, so a family stem in a query earns nothing here.
- Query: the `fts5` terms (each token, searched in every column) plus every run of two or more **adjacent** query
  tokens joined in order (`AX 104 8` -> `ax104`, `ax1048`, `1048`), each restricted to the `normid` column
  (`normid : "ax1048"`). A joined run can therefore match only a normalised ID, never a description word: `24 V`
  does not turn into a match on `24v` in a description. Runs stop at the length of the longest normalised catalog ID,
  since nothing longer can match. Tokens are never joined across a word in between, and nothing else is added.
- Separators of any kind split the query, including the non-breaking hyphen (U+2011), so `AX‑104‑8`, `AX 104 8`,
  `AX104-8` and `ax1048` all reach `AX-104-8`, where `fts5` returns nothing for `ax1048`.
- Scoring: FTS5's `bm25()` over both columns with equal column weights. The plain `fts5` index and its fusion are unchanged.

### `bm25s`

- `bm25s.BM25(method="lucene")` with the library defaults `k1 = 1.5`, `b = 0.75`; IDF
  `log(1 + (N - df + 0.5) / (df + 0.5))`, so every matching term scores above zero.
- Tokens: the same `unicode61`-style alphanumeric runs as `fts5`, case-folded, no stemming, no stop words, and
  **single characters kept**. `bm25s.tokenize` drops one-character tokens by default (`\b\w\w+\b`). That would
  erase the very suffix (`-8` versus `-B`) that this benchmark is about (pattern read in bm25s 0.3.17,
  `bm25s/tokenization.py`) and turn a tokenizer default into a
  retrieval result, so tokens are passed in pre-split.
- Query terms are deduplicated; terms missing from the index are dropped; a query with none left returns nothing. If the entire catalog has no alphanumeric tokens, this method abstains without building an empty index.

### `ngram`

- Analyzer: character n-grams of length 3 to 5 inside space-padded words, case-folded, built like scikit-learn's
  `TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))`.
- Weights: sublinear term frequency `1 + log(tf)`, smooth IDF `log((1 + N) / (1 + df)) + 1`, L2-normalised rows,
  cosine similarity. Query n-grams missing from the document vocabulary are ignored.
- Written in numpy with an inverted index, so the core needs no scikit-learn or scipy. Separators stay in the text,
  so `ax1048` shares n-grams like `104` with `AX-104-8` without matching it exactly: the n-gram model recovers
  hyphen-dropped IDs that BM25 misses entirely (a test checks both sides).

### Dense (`vectors`)

- Cosine similarity between query and document vectors. Normalize and accumulate in float64 before rounding scores, so a float32 matrix-multiplication kernel does not decide a close tie.
- Every document gets a score, so a dense list has `min(k, catalog size)` rows, except for a query whose vector is all zeros:
  it has no direction, so the list is empty.
- The bundled demo reads both query and document vectors from the committed cache. A new catalog can be encoded locally.

### `rrf-<key>` and `rrf-normid-<key>`: two fusions per dense model

- Each pair uses the same dense ranking. `rrf-<key>` uses plain `fts5`; `rrf-normid-<key>` uses `fts5+normid`.
  Compare them to measure the effect of indexing the normalised ID without changing the model or the fusion rule.
- Both use equal-weight reciprocal rank fusion: `score(d) = 1 / (60 + rank_lexical(d)) + 1 / (60 + rank_dense(d))`.
  A list where `d` is missing adds nothing. Other encoders and their order do not affect either row.
  `60` is the constant from Cormack, Clarke and Buettcher, "Reciprocal rank fusion outperforms Condorcet and
  individual rank learning methods", SIGIR 2009,
  [doi:10.1145/1571941.1572114](https://doi.org/10.1145/1571941.1572114) (metadata read from Crossref 2026-12-06).
- Each component list goes 100 deep (`RRF_DEPTH`, or `k` if larger) into the fusion.
- Tied component scores share a rank (competition ranking 1, 2, 2, 4), so a tie gives both items the same credit
  instead of letting the tie-breaker hand one of them a better rank.

#### Fusion ties

A lexical winner and a vector winner can swap ranks and end up with the same fused score. The main table uses
the neutral ID order below. The sensitivity run (`lexical_ties=True`) changes only this last decision: among
equal fused scores, prefer the better lexical competition rank. Missing lexical hits come last. Equal lexical ranks
still use the neutral order. The query set, fusion weights, scores and ranking depth stay fixed. The generated
field `lexical_tie_wrong` reports the wrong-sibling rate on recoverable ID queries for each normalized-ID hybrid.
Neither policy sees the target.

### `exact-tiered` and `exact-normalised`: the identifier columns alone

Both columns share steps 1 to 4; they differ only in how step 5 orders the candidates.

1. **Normalise.** An identifier is case-folded and stripped of every separator: `AX-104-8`, `ax 104 8` and `AX1048`
   all become `ax1048`. Leading zeros (`RT-0815` versus `RT-815`) and OCR look-alikes (`O` versus `0`) are kept,
   because folding them would merge distinct catalog items. An ID with no letters or digits (`-/-`) has no key and
   is never matched.
2. **Find token-aligned spans.** The query is split into the same alphanumeric tokens, and a key matches only a run
   of *whole* tokens whose concatenation equals it. So `AX-104 8` and `ax1048` match the ID `AX-104-8`, but:
   - `AX-10` (a family) never matches inside `AX-104-8`, and `AX-104` never matches inside `AX1045` or `XAX-104`;
   - the ID `AX-104-8` never matches inside `AX-104-89` or `AX1048X`.
3. **Resolve overlaps longest first.** All ID and family matches are collected, then taken longest key first; a
   match that overlaps one already taken is dropped. At equal length an ID beats a family, then the leftmost wins.
   - `KV-220-EU` selects the regional variant, not `KV-220`.
   - If the query says `AX-104-S for 24 V` and the catalog has both an item with ID `AX-104` and a family `AX-104-S`,
     the longer family wins and the shorter ID inside it is ignored.
4. **Pick the candidates.** If any selected match is a full ID, the candidates are the rows with those IDs.
   Otherwise they are all rows of the matched families. Otherwise the column **abstains**: an empty list.
   Several IDs in one query (`replace AX-104-8 with AX-104-S`) give all of them.
   - **An ID that is also a family stem.** Real catalogs list a base model next to its variants: bearing `6205` with
     `6205-2RS` and `6205-2Z`, all in family `6205`. When a selected ID span's key is also a family stem, the
     candidates are the union of that ID's rows and the family's rows, each row once. Without the union, the query
     `6205 bearing with metal shields` would leave only `6205`, and no rerank could reach `6205-2Z`.
5. **Order them by tier, then neutrally.** Each candidate gets the best tier it earns:

   | Tier | `exact-tiered` | `exact-normalised` |
   |---|---|---|
   | 0 | literal ID: the case-folded query text of the span equals the case-folded ID | (not used) |
   | 1 | normalised ID: the ID's key equals the span's key | normalised ID |
   | 2 | family: a row added through a family stem (step 4) | family |

   Inside a tier the lookup cannot tell candidates apart, so they come out in the neutral tie order (below). For a
   family match that is an arbitrary order of the siblings; for a qualifier query (`the 24 V version of AX-104`) it
   is the honest result of a lookup that cannot read meaning. The base ID of step 4 comes before its variants in
   both columns, so a query that names only `6205` gets `6205` first.

**The literal tier.** Separator siblings are distinct catalog items that normalise to the same key, e.g. `AX-104-X1`,
`AX-104 X1` and `AX-104-X-1`. `exact-normalised` returns all of them in hash order for any of the three queries, so
even the literal query `AX-104 X1` gets its own item first only when the hash happens to agree. `exact-tiered` puts
the item whose ID is literally in the query first. Details:

- Match the whole case-folded ID at the selected token span, including any leading or trailing ID punctuation. If `RX` and `RX#` share a key, `find RX#` prefers the longer literal spelling. Ordinary wrapping punctuation still allows `(AX-104 X1)` to match `AX-104 X1`. A non-breaking hyphen, doubled hyphen or underscore in place of the ID's hyphen is not literal; in that case use the normalised order.
- The literal test runs only inside a span that step 3 already selected, so a literal never matches part of a
  longer ID: `AX-104 X1-B` selects the ID `AX-104-X1-B`, not `AX-104 X1`.
- A query that names no ID literally (`AX104X1`, an OCR-noised or re-spaced ID) is ordered exactly as in
  `exact-normalised`.

**Known limit.** Separator-insensitive matching can join words: if the catalog has an ID `A100`, the query
`a 100 W adapter` matches it. This is the price of matching `AX 104 8` to `AX-104-8`; the benchmark keeps it.

### `exact+rerank`: the identifier column with a semantic rerank

- The candidates of `exact-tiered`, ordered by tier first and by the primary dense model's cosine inside a tier,
  instead of the neutral order. This is where meaning enters: among the siblings of family `AX-104`, the 24 V one
  should rank first for `AX-104 for 24 V`, and of separator siblings that the query names only in a normalised form
  (`ax 1048`) the one whose description fits wins. A literal ID in the query stays first whatever the dense model
  prefers.
- **A base ID with an attribute.** When the query has tokens outside its ID and family spans (an attribute, as in
  `6205 bearing with metal shields`), the family rows added in step 4 join the tier of the ID they extend, so the
  dense model chooses among `6205`, `6205-2RS` and `6205-2Z`. A query that is only the ID (`6205`, `(6205)`) keeps
  the base item first. A full variant ID (`6205-2Z`) is a longer span, so it returns that variant alone.
- The primary model is the first vector key (`minilm` in the bundled runs). Unlike the fusion this column is
  computed once, because its tiers, not the dense model, decide every ID query that names one item; the dense model
  matters only inside a family or among separator siblings.
- The list holds only candidates (the ID rows, plus the family when the ID is also a family stem, or the family
  alone); it is never padded with rows from outside.
- **Fallback.** When the lookup abstains (no ID and no family in the query: description-only queries, OCR-noised
  IDs like `AX-1O4-8`), `exact+rerank` returns the primary dense list unchanged. In this baseline the ID column narrows the result when an ID is present, and semantic search answers otherwise. Without
  the fallback this retriever would score zero on every query the ID column cannot parse, and the comparison would
  only restate the abstentions of the exact columns. On those queries it equals the dense model by construction, which the
  results tables make visible.

## Rules shared by all retrievers

- **Genuine matches only.** `fts5`, `bm25s` and `ngram` return only documents that share at least one token or
  n-gram with the query (raw score above zero), and so does `fts5+normid`. No zero-score tail is added to fill a list.
  The exact columns return only lookup hits. Dense models score every document, so they always fill the list.
- **Depth.** Each list holds `min(k, genuine matches)` unique row indices, `k = 10` by default, so Recall@10
  is defined whenever ten genuine matches exist; it can be shorter or empty.
- **Ties are independent of row order.** Before ordering, scores are rounded to significant digits (6 for float32
  outputs: dense cosine and `bm25s`; 10 for float64: FTS5, n-gram, RRF), so floating-point noise cannot decide a tie.
  Rounding is relative because FTS5 scores can be as small as `1e-6`. Exact ties are then broken by a neutral key:
  the SHA-256 of the item ID. Shuffling the catalog rows (with the vectors) gives the same ranked IDs for every
  retriever (tested on a 300-item catalog full of confusers). The plain ID order is not used as a tie-breaker
  because it is biased: it would always put `AX-104-8` before `AX-104-B` (digits sort before letters), which is
  exactly the pair the benchmark measures.
- **Determinism.** No randomness; the same input gives the same output.

## Speed and dependencies

- The core needs numpy and `bm25s`; `sqlite3` is in the standard library. `bm25s` 0.3.17 has a hard dependency on
  numpy alone, so scipy is not needed. It is imported only when `rank` runs.
- The reference environment is in `uv.lock`; Python needs `sqlite3` with FTS5 compiled in. Inspect it with `uv run python -c 'import numpy, sqlite3; print(numpy.__version__, sqlite3.sqlite_version)'`.
- `tests/test_rank.py::test_demo_sized_run_is_fast` checks that 1,200 queries over 300 items with one 64-dimension
  dense model finish in under 10 seconds. Reproduce the tests with `uv run pytest tests/test_rank.py -q`.

## Reproduce

```bash
uv run pytest tests/test_rank.py -q
```

Every behaviour on this page is covered by a test in [`tests/test_rank.py`](../tests/test_rank.py): token handling
of each lexical model, the `fts5+normid` field (separators, non-breaking hyphens, no description noise, adjacency),
no zero-score padding, FTS5's IDF clamp, RRF arithmetic, both lexical components per model and tie handling, every exact-column
guard (substrings, longest match, ID versus family, leading zeros, separator-only IDs), the literal tier against
separator siblings and longer IDs, a base item listed with its variants (bare ID, ID with an attribute, full
variant ID, row order), the rerank and its fallback, row-order invariance, and input validation.
