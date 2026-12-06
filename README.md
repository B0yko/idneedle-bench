# idneedle-bench: wrong-sibling rate in catalog search

A search for a part number can return its one-character sibling. A lookup can make the opposite mistake: it finds the family but ignores “the 24 V version.” This benchmark tests both on a seeded catalog and on constructed confusers in real product titles.

<!-- finding:start -->
On the seeded catalog (96 IDs), the identifier wrong-sibling rate at rank one was 14.4% for minilm, 8.3% for FTS5 BM25, 16.0% for hybrid RRF, and 12.5% for exact ID plus reranking. On qualifier queries, the bare exact column returned the right item first 50.0% of the time, versus 97.9% for RRF. With separators removed, exact lookup hit 88/96 targets at rank one; character n-grams hit 68/96.
<!-- finding:end -->

## Demo

```sh
uv run --locked idneedle-bench demo
```

<!-- demo:start -->
```text
Seeded catalog | 96 items, 48 families
Query counts: 480 identifier, 96 qualifier, 96 description
retriever       ID wrong@1   ID hit@1 qual hit@1 desc hit@1
fts5                  8.3%      66.7%      94.8%      95.8%
bm25s                 8.3%      66.7%      94.8%      95.8%
ngram                10.2%      89.8%     100.0%     100.0%
minilm               14.4%      32.1%      79.2%      96.9%
bge                  24.2%      54.2%      86.5%      93.8%
rrf                  16.0%      52.3%      97.9%      97.9%
exact                13.3%      78.8%      50.0%       0.0%
exact+rerank         12.5%      82.3%      97.9%      96.9%

Constructed confusers on real ESCI titles | 48 items, 24 families
Query counts: 240 identifier, 48 qualifier, 48 description
retriever       ID wrong@1   ID hit@1 qual hit@1 desc hit@1
fts5                  8.3%      65.0%      83.3%      87.5%
bm25s                 8.3%      65.0%      83.3%      85.4%
ngram                 9.6%      90.4%      87.5%      85.4%
minilm               21.2%      65.8%      75.0%      68.8%
bge                  25.8%      65.8%      75.0%      83.3%
rrf                  19.2%      78.8%      81.2%      83.3%
exact                13.3%      76.7%      50.0%       0.0%
exact+rerank         14.2%      84.2%      79.2%      68.8%

Selected contrasts (first eligible query in file order):
'MQ-338-S' -> minilm: MQ-338-5 | exact: MQ-338-S | target: MQ-338-S
'PK-260 with table mounting' -> rrf: PK-260-1 | exact: PK-260-I | target: PK-260-1
```
<!-- demo:end -->

`ID wrong@1` counts queries where the first result is a different item in the target family. A wrong result from another family is a miss, but not a sibling swap. `hit@1` requires the labeled item itself.

## Install from source

Use [uv](https://docs.astral.sh/uv/) and Python 3.11 or newer with SQLite FTS5. Install dependencies once; the demo and tests then run without a network or a model download.

```sh
git clone git@github.com:B0yko/idneedle-bench.git
cd idneedle-bench
uv sync --locked
uv run --locked idneedle-bench demo
uv run --offline pytest -q
```

## Run your own catalog

`catalog.csv` has `id,family,description`. A family is a searchable stem that groups near-identical items, not a product category. Each line in `queries.jsonl` has `text`, `target` (a catalog ID), `kind` (`identifier`, `qualifier`, or `description`), `variant` (query template or noise label), and `confuser_type` (family construction rule). The [four-row example](examples/catalog.csv) and [its queries](examples/queries.jsonl) show the format.

```sh
uv run --extra models idneedle-bench run --catalog examples/catalog.csv --queries examples/queries.jsonl --out my-results
```

This path downloads the pinned open models on first use and encodes the supplied text locally. To save a cache for later, run `uv run --extra models python -m idneedle_bench.encode examples`. Then pass `--vectors examples/vectors.npz` to `run` without the models extra. A fingerprint rejects changed text or reordered rows. No service receives catalog or query text.

## How the ranking works

All text retrievers read the same ID and description. The structured baselines also get the catalog's ID and family columns; they do not get the target ID or query class. Hybrid RRF (reciprocal rank fusion) combines the positions assigned by FTS5 BM25 and MiniLM. The exact column alone cannot use a material or voltage qualifier to break a tie. The reranker can. [Ranking rules and tie policy](docs/retrievers.md) · [Model revisions and licenses](docs/models.md).

## Results and reproduction

The demo recomputes rankings from committed vectors. `make report` also calculates family-paired intervals and regenerates this page, the [result card](results/card.md), [machine-readable results](results/results.json) and figures. `make results` starts one step earlier: it regenerates the data and re-encodes the text on CPU. [Method, metric definitions and uncertainty](docs/method.md) · [Data provenance](docs/datasets.md).

<a href="results/wrong-sibling-light.png#gh-light-mode-only"><img src="results/wrong-sibling-light.png" alt="Identifier wrong-sibling rates by retriever on each catalog"></a>
<a href="results/wrong-sibling-dark.png#gh-dark-mode-only"><img src="results/wrong-sibling-dark.png" alt="Identifier wrong-sibling rates by retriever on each catalog"></a>

## Limits

The ESCI titles are real. Their sibling items and target labels are constructed for this experiment, not Amazon relevance judgments. Neither catalog estimates how often a production system returns the wrong SKU. Some noisy strings also identify a real sibling; the label records the intended item even when a searcher could not infer it. The [per-variant counts](results/results.json) keep those cases visible. Treat lexical ties, abstentions, and a wrong result from a different family separately from sibling swaps.

## Related work

[BEIR](https://github.com/beir-cellar/beir) evaluates retrieval across tasks; [TREC Product Search](https://trec-product-search.github.io/) evaluates product search. [Amazon ESCI](https://github.com/amazon-science/esci-data) labels exact, substitute, complement and irrelevant products. Here the label is narrower: did the retriever rank the intended identifier above its constructed sibling? A [reported hybrid-search failure](https://github.com/Srinivas26k/srvdb/issues/94) illustrates the problem; it does not establish how common it is. Links checked 2026-12-06.

## Citation and license

[Andrii Boiko](https://boiko.ai). For citation metadata use [CITATION.cff](CITATION.cff). Code and authored fixtures: [Apache-2.0](LICENSE). See [dataset notices](docs/datasets.md) for the ESCI derivative and [model notices](docs/models.md) for the encoders.
