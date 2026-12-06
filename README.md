# idneedle-bench: wrong-sibling rate in catalog search

A search for a part number can return its one-character sibling. A lookup can make the opposite mistake: it finds the family but ignores “the 24 V version.” This benchmark tests both on a seeded catalog and on constructed confusers in real product titles.

<!-- finding:start -->
On 414 recoverable seeded ID queries, rank-one sibling errors and correct hits were: MiniLM (13.5% wrong, 36.7% correct), BGE (19.6% wrong, 58.9% correct), and literal-first exact lookup (2.2% wrong, 88.6% correct). [Full grid for every retriever and both catalogs](#demo).

With separators removed, exact lookup hit 85/85 recoverable IDs, plain FTS5 hit 0/85, FTS5 with a normalized-ID token hit 85/85, and n-grams hit 63/85. When the qualifier was paraphrased without shared words, character n-grams hit 51/102 seeded targets at rank one, MiniLM fusion 70/102, BGE fusion 83/102, and exact lookup plus reranking 75/102. Collision controls are reported separately; they are not in the ID headline.
<!-- finding:end -->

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
minilm                  13.5%       36.7%       75.5%       52.9%       96.1%       31.2%       17.5%
bge                     19.6%       58.9%       91.2%       71.6%      100.0%       75.0%       38.8%
rrf-minilm              14.3%       58.0%       94.1%       68.6%       98.0%       56.2%       25.0%
rrf-bge                 13.3%       70.8%       97.1%       81.4%      100.0%       87.5%       37.5%
exact-tiered             2.2%       88.6%       49.0%       49.0%        0.0%      100.0%       20.0%
exact-normalised         2.2%       88.6%       49.0%       49.0%        0.0%      100.0%       50.0%
exact+rerank             2.7%       90.6%       95.1%       73.5%       96.1%      100.0%       18.8%

Constructed confusers on real ESCI titles | 48 items, 24 families
ID columns: 192 recoverable ID / 240 identifier queries. Flagged controls: 8 OCR collision, 40 separator-family.
Qualifier queries: 96 total (48 lexical, 48 paraphrase); 48 description-only.
retriever          ID wrong@1    ID hit@1   lex hit@1  para hit@1  desc hit@1 OCR wrong@1 sep wrong@1
fts5                     2.1%       68.8%       95.8%       50.0%      100.0%      100.0%       20.0%
fts5+normid              2.1%       89.6%       95.8%       50.0%      100.0%      100.0%       30.0%
bm25s                    2.1%       68.8%       95.8%       50.0%      100.0%      100.0%       20.0%
ngram                    4.2%       95.8%      100.0%       50.0%      100.0%      100.0%       10.0%
minilm                  19.3%       65.1%       68.8%       52.1%       81.2%       75.0%       40.0%
bge                     13.5%       77.6%       83.3%       58.3%       89.6%       75.0%       42.5%
rrf-minilm              14.6%       82.8%       83.3%       62.5%       87.5%       75.0%       27.5%
rrf-bge                 13.5%       84.4%       89.6%       64.6%       95.8%       75.0%       40.0%
exact-tiered             2.1%       85.4%       50.0%       50.0%        0.0%      100.0%       20.0%
exact-normalised         2.1%       85.4%       50.0%       50.0%        0.0%      100.0%       50.0%
exact+rerank             3.6%       94.3%       70.8%       62.5%       81.2%      100.0%       20.0%

Examples (first eligible in file order):
identifier: 'rv-325-eu' (target RV-325-EU)
  minilm: RV-325-AU | exact-tiered: RV-325-EU
paraphrase: 'HZ-273 warning tone' (target HZ-273 X1)
  ngram: HZ-273 X1 | rrf-minilm: HZ-273 X1 | rrf-bge: HZ-273 X1 | exact-tiered: HZ-273 X1 | exact+rerank: HZ-273 X1
```
<!-- demo:end -->

`ID wrong@1` and `ID hit@1` use the recoverable ID subset. `OCR wrong@1` and `sep wrong@1` use the flagged controls, not that subset. `lex` and `para` are lexical and zero-overlap paraphrased qualifiers. Wrong@1 counts queries where the first result is a different item in the target family. A wrong result from another family is a miss, but not a sibling swap. `hit@1` requires the labeled item itself.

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

`catalog.csv` has `id,family,description`. A family is a searchable stem that groups near-identical items, not a product category. Each line in `queries.jsonl` has `text`, `target` (a catalog ID), `kind` (`identifier`, `qualifier`, or `description`), `variant` (query template or noise label), and `confuser_type` (family construction rule). Optional `id_bucket` (`recoverable`, `ocr_collision`, `separator_family`) and `qualifier_mode` (`lexical`, `paraphrase`) add scored subgroups. Without these annotations, the grid reports full classes; it never infers recoverability from a ranking. Blank lines are ignored. The [four-row example](examples/catalog.csv) and [its queries](examples/queries.jsonl) show the format.

```sh
uv run --extra models idneedle-bench run --catalog examples/catalog.csv --queries examples/queries.jsonl --out my-results
```

This path downloads the pinned open models on first use and encodes the supplied text locally. To save a cache for later, run `uv run --extra models python -m idneedle_bench.encode examples`. Then pass `--vectors examples/vectors.npz` to `run` without the models extra. A fingerprint rejects changed text or reordered rows. No service receives catalog or query text.

## How the ranking works

All text retrievers read the same ID and description. The structured baselines also get the catalog's ID and family columns; they do not get the target ID or query class. `fts5+normid` gives BM25 an extra normalized-ID token; plain `fts5` does not. Hybrid RRF (reciprocal rank fusion) combines FTS5 BM25 with MiniLM and BGE separately. `exact-tiered` tries literal spelling first; `exact-normalised` always strips separators. The exact column alone cannot use a material or voltage qualifier to break a tie. The reranker can. [Ranking rules and tie policy](docs/retrievers.md) · [Model revisions and licenses](docs/models.md).

## Results and reproduction

The demo recomputes rankings from committed vectors. `make report` also calculates family-paired intervals and regenerates this page, the [result card](results/card.md), [machine-readable results](results/results.json) and figures. `make results` starts one step earlier: it regenerates the data and re-encodes the text on CPU. [Method, metric definitions and uncertainty](docs/method.md) · [Data provenance](docs/datasets.md).

<a href="results/wrong-sibling-light.png#gh-light-mode-only"><img src="results/wrong-sibling-light.png" alt="Recoverable-ID wrong-sibling rates by retriever on each catalog"></a>
<a href="results/wrong-sibling-dark.png#gh-dark-mode-only"><img src="results/wrong-sibling-dark.png" alt="Recoverable-ID wrong-sibling rates by retriever on each catalog"></a>

## Limits

The ESCI titles are real. Their sibling items and target labels are constructed for this experiment, not Amazon relevance judgments. Neither catalog estimates how often a production system returns the wrong SKU. Some noisy strings also identify a real sibling; the label records the intended item even when a searcher could not infer it. The [per-variant counts](results/results.json) keep those cases visible. Treat lexical ties, abstentions, and a wrong result from a different family separately from sibling swaps.

## Related work

[BEIR](https://github.com/beir-cellar/beir) evaluates retrieval across tasks; [TREC Product Search](https://trec-product-search.github.io/) evaluates product search. [Amazon ESCI](https://github.com/amazon-science/esci-data) labels exact, substitute, complement and irrelevant products. Here the label is narrower: did the retriever rank the intended identifier above its constructed sibling? A [reported hybrid-search failure](https://github.com/Srinivas26k/srvdb/issues/94) illustrates the problem; it does not establish how common it is. Links checked 2026-12-06.

## Citation and license

[Andrii Boiko](https://boiko.ai). For citation metadata use [CITATION.cff](CITATION.cff). Code and authored fixtures: [Apache-2.0](LICENSE). See [dataset notices](docs/datasets.md) for the ESCI derivative and [model notices](docs/models.md) for the encoders.
