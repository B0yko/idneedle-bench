# idneedle-bench: wrong-sibling rate in catalog search

<!-- finding:start -->
For `rv-325-eu`, MiniLM returned `RV-325-AU`. Literal-first lookup returned the requested SKU, `RV-325-EU`.

**Wrong-sibling rate** is the share of queries where the first result is a different item in the requested family. Results from other families and searches that return nothing count as neither swaps nor hits.

First results for 414 generated ID queries across 42 target families in the seeded catalog. This [recoverable subset](docs/method.md#which-queries-are-in-the-headline) excludes OCR collisions and separator-only families. Different spellings of the same ID count separately. Brackets show 95% intervals from [resampling whole families](docs/method.md).

| Lookup | Wrong sibling | Requested item |
|---|---:|---:|
| MiniLM | 14.0% (58/414) [8.7%, 19.4%] | 39.1% (162/414) [28.7%, 48.9%] |
| BGE | 19.6% (81/414) [14.6%, 25.2%] | 58.9% (244/414) [52.3%, 66.0%] |
| Normalized-ID BM25 | 2.2% (9/414) [1.0%, 3.4%] | 94.0% (389/414) [91.7%, 96.1%] |
| Normalized-ID BM25 + MiniLM | 11.6% (48/414) [7.8%, 15.9%] | 73.4% (304/414) [66.1%, 80.2%] |
| Normalized-ID BM25 + BGE | 9.2% (38/414) [5.2%, 13.4%] | 83.6% (346/414) [78.3%, 88.3%] |
| Literal ID, then normalized ID | 2.2% (9/414) [1.0%, 3.4%] | 88.6% (367/414) [86.2%, 91.3%] |

The hybrids combine BM25 and vector rankings with equal-weight reciprocal rank fusion. Tied scores use a fixed hash of the ID. Changing only that tie-break to prefer the higher BM25 rank gives wrong-sibling rates of 9.2% (MiniLM) and 3.9% (BGE) on the same queries. [Tie policy](docs/retrievers.md#fusion-ties).

The small encoders run locally on CPU: `sentence-transformers/all-MiniLM-L6-v2` (22.7M parameters, 2021) and `BAAI/bge-small-en-v1.5` (33.4M parameters, 2023). [Model sources](docs/models.md#model-recipes).

Each catalog vector combines an ID with its description. Across both encoders and catalogs, mean cosine similarity ranged from 0.904 to 0.989 for sibling records and from 0.327 to 0.655 across families. These are [catalog averages](docs/method.md#why-compare-the-vectors), not an explanation for any particular miss.

ID-only lookup ignores attributes. On seeded paraphrases, reranking within the matched family put the target first on 75/102 queries, versus 50/102 for lookup alone and 51/102 for character n-grams. On seeded description-only queries, BGE hit 102/102. [Every method, both catalogs](#demo).
<!-- finding:end -->

<a href="results/wrong-sibling-light.png#gh-light-mode-only"><img src="results/wrong-sibling-light.png" alt="Wrong sibling and correct item at rank one, on both catalogs; values in the demo below"></a>
<a href="results/wrong-sibling-dark.png#gh-dark-mode-only"><img src="results/wrong-sibling-dark.png" alt="Wrong sibling and correct item at rank one, on both catalogs; values in the demo below"></a>

## Demo

```sh
uv run --locked idneedle-bench demo
```

<!-- demo:start -->
```text
Seeded catalog | 102 items, 50 families
ID columns: 414 recoverable ID / 510 identifier queries. Flagged controls: 16 OCR collision, 80 separator-family.
Qualifier queries: 204 total (102 lexical, 102 paraphrase); 102 description-only.
retriever          ID wrong@1    ID hit@1   lex hit@1  para hit@1  desc hit@1 OCR wrong@1 sep wrong@1
fts5                     2.2%       71.0%      100.0%       49.0%      100.0%      100.0%       20.0%
fts5+normid              2.2%       94.0%      100.0%       49.0%      100.0%      100.0%       30.0%
bm25s                    2.2%       71.0%      100.0%       49.0%      100.0%      100.0%       20.0%
ngram                    6.0%       94.0%      100.0%       50.0%      100.0%      100.0%       11.2%
minilm                  14.0%       39.1%       76.5%       52.9%       96.1%       18.8%       20.0%
bge                     19.6%       58.9%       91.2%       71.6%      100.0%       75.0%       38.8%
rrf-minilm              15.0%       58.0%       96.1%       67.6%       98.0%       56.2%       23.8%
rrf-bge                 13.3%       70.8%       97.1%       81.4%      100.0%       87.5%       37.5%
rrf-normid-minilm       11.6%       73.4%       96.1%       67.6%       98.0%       56.2%       31.2%
rrf-normid-bge           9.2%       83.6%       97.1%       81.4%      100.0%       87.5%       46.2%
exact-tiered             2.2%       88.6%       49.0%       49.0%        0.0%      100.0%       20.0%
exact-normalised         2.2%       88.6%       49.0%       49.0%        0.0%      100.0%       50.0%
exact+rerank             2.2%       91.1%       97.1%       73.5%       96.1%      100.0%       18.8%

Constructed confusers on real ESCI titles | 48 items, 24 families
ID columns: 192 recoverable ID / 240 identifier queries. Flagged controls: 8 OCR collision, 40 separator-family.
Qualifier queries: 96 total (48 lexical, 48 paraphrase); 48 description-only.
retriever          ID wrong@1    ID hit@1   lex hit@1  para hit@1  desc hit@1 OCR wrong@1 sep wrong@1
fts5                     2.1%       68.8%       95.8%       50.0%      100.0%      100.0%       20.0%
fts5+normid              2.1%       89.6%       95.8%       50.0%      100.0%      100.0%       30.0%
bm25s                    2.1%       68.8%       95.8%       50.0%      100.0%      100.0%       20.0%
ngram                    4.2%       95.8%      100.0%       50.0%      100.0%      100.0%       10.0%
minilm                  17.7%       64.6%       75.0%       62.5%       77.1%       87.5%       50.0%
bge                     13.5%       77.6%       83.3%       58.3%       89.6%       75.0%       42.5%
rrf-minilm              13.5%       83.3%       85.4%       72.9%       91.7%       87.5%       40.0%
rrf-bge                 13.5%       84.4%       89.6%       64.6%       95.8%       75.0%       40.0%
rrf-normid-minilm        6.8%       93.2%       85.4%       72.9%       91.7%       87.5%       40.0%
rrf-normid-bge           7.8%       91.1%       89.6%       64.6%       95.8%       75.0%       40.0%
exact-tiered             2.1%       85.4%       50.0%       50.0%        0.0%      100.0%       20.0%
exact-normalised         2.1%       85.4%       50.0%       50.0%        0.0%      100.0%       50.0%
exact+rerank             3.6%       94.3%       77.1%       72.9%       77.1%      100.0%       20.0%

Examples (first eligible in file order):
identifier: 'rv-325-eu' (target RV-325-EU)
  minilm: RV-325-AU | exact-tiered: RV-325-EU
paraphrase (exact-tiered miss, exact+rerank hit): 'HZ-481 warning tone' (target HZ-481-EU)
  ngram: HZ-481-AU | rrf-minilm: HZ-481-EU | rrf-bge: HZ-481-EU | exact-tiered: HZ-481-AU | exact+rerank: HZ-481-EU
```
<!-- demo:end -->

`ID wrong@1` and `ID hit@1` use the recoverable ID subset. `OCR wrong@1` and `sep wrong@1` use the flagged controls, not that subset. `lex` and `para` are lexical and zero-overlap paraphrased qualifiers. Wrong@1 counts queries where the first result is a different item in the target family. A wrong result from another family is a miss, but not a sibling swap. `hit@1` requires the labeled item itself. NearMissRate@k also counts a sibling below the correct item in the first k results.

## Install from source

<!-- install:start -->
Use [uv](https://docs.astral.sh/uv/) and Python `>=3.11` with SQLite FTS5. After installation, the demo and tests need neither a network connection nor model weights.
<!-- install:end -->

```sh
git clone https://github.com/B0yko/idneedle-bench.git
cd idneedle-bench
uv sync --locked
uv run --locked idneedle-bench demo
uv run --offline pytest -q
```

## Can I verify the published results without downloading models?

Yes. From the checkout, after `uv sync --locked`:

```sh
uv run --locked --offline python tools/report.py --check
```

This ranks the bundled queries again, recomputes intervals and checks the [JSON](results/results.json), [result card](results/card.md), README and figures. It uses the stored embeddings. [Re-encoding the text](docs/models.md) is a separate check.

## Run your own catalog

`catalog.csv` has `id,family,description`. A family is a searchable stem that groups near-identical items, not a product category. Each line in `queries.jsonl` has `text`, `target` (a catalog ID), `kind` (`identifier`, `qualifier`, or `description`), `variant` (query template or noise label), and `confuser_type` (family construction rule). Optional `id_bucket` (`recoverable`, `ocr_collision`, `separator_family`) and `qualifier_mode` (`lexical`, `paraphrase`) add scored subgroups. The grid uses all IDs if any ID lacks a bucket or none is marked recoverable. With incomplete qualifier labels it also shows the full qualifier rate. The JSON retains every annotated subgroup. Blank lines are ignored.

The [example catalog](examples/catalog.csv) and [its queries](examples/queries.jsonl) include a part number with the separators removed. Compare it with the sibling in the [worked example](docs/method.md#try-an-ocr-confusable-pair).

```sh
uv run --extra models idneedle-bench run --catalog examples/catalog.csv --queries examples/queries.jsonl --out my-results
```

<!-- download:start -->
The first custom run downloads about 225 MB (214 MiB) of pinned model files, then encodes the text locally. The demo skips this download.
<!-- download:end -->

To save a cache for later, run `uv run --extra models python -m idneedle_bench.encode examples`. Then pass `--vectors examples/vectors.npz` to `run` without the models extra. A fingerprint rejects changed text or reordered rows. No service receives catalog or query text.

The output records separate file hashes for the catalog, queries and supplied cache. The cache fingerprint covers text and order, not relevance labels. A label correction can change the scores without changing a vector. Compare the file hashes before comparing runs.

## How the ranking works

All text retrievers read the same ID and description. The structured baselines also get the catalog's ID and family columns; they do not get the target ID or query class. `fts5+normid` gives BM25 an extra normalized-ID token; plain `fts5` does not. Hybrid RRF (reciprocal rank fusion) combines each encoder with either plain BM25 (`rrf-…`) or BM25 with the normalized-ID field (`rrf-normid-…`), at the same weights. `exact-tiered` tries literal spelling first; `exact-normalised` always strips separators. The exact column alone cannot use a material or voltage qualifier to break a tie. The reranker can. [Ranking rules and tie policy](docs/retrievers.md) · [Model revisions and licenses](docs/models.md).

## Results and reproduction

The demo recomputes rankings from committed vectors. `make report` also calculates family-paired intervals and regenerates this page, the [result card](results/card.md), [machine-readable results](results/results.json) and figures. `make results` starts one step earlier: it regenerates the data and re-encodes the text on CPU. [Method, metric definitions and uncertainty](docs/method.md) · [Data provenance](docs/datasets.md).

## Limits

The ESCI titles are real. Their sibling items and target labels are constructed for this experiment, not Amazon relevance judgments. The rates describe two small English encoders on these catalogs, not vector search in general or the frequency of wrong SKUs in production. Some noisy strings also identify a real sibling; the label records the intended item even when a searcher could not infer it. The [per-variant counts](results/results.json) keep those cases visible. Treat lexical ties, abstentions, and a wrong result from a different family separately from sibling swaps.

## Related work

[Hybrid Search Benchmark](https://github.com/TrebaDripat/hybrid-search-benchmark) compares lexical and hybrid retrieval on industrial SKUs. [Hybrid Search RAG](https://github.com/Guilherme-pxt/hybrid-search-rag) measures wrong-entity collisions. Here the error depends on *which* item beat the target: a sibling, not just any other result.

[BEIR](https://github.com/beir-cellar/beir) evaluates retrieval across tasks; [TREC Product Search](https://trec-product-search.github.io/) evaluates product search. [Amazon ESCI](https://github.com/amazon-science/esci-data) labels exact, substitute, complement and irrelevant products. Here the label is narrower: did the retriever rank the intended identifier above its constructed sibling? A [reported hybrid-search failure](https://github.com/Srinivas26k/srvdb/issues/94) illustrates the problem; it does not establish how common it is.

Agrawal et al., [Improving Search Suggestions for Alphanumeric Queries](https://arxiv.org/abs/2604.07364v1) (2026-04-01), study suggestions for part numbers, SKUs and model codes using character-level binary codes and optional edit-distance reranking. Their A/B test evaluates suggestions; this benchmark measures which catalog record came first. Links checked 2026-12-06.

[Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)

## Citation and license

[Andrii Boiko](https://boiko.ai). For citation metadata use [CITATION.cff](CITATION.cff). Code and authored fixtures: [Apache-2.0](LICENSE). See [dataset notices](docs/datasets.md) for the ESCI derivative and [model notices](docs/models.md) for the encoders.
