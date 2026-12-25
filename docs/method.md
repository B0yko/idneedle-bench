# Measuring wrong-sibling rate

The unit is a query with one labeled target. All queries in one run search the entire catalog in that file. No ESCI items are mixed into the seeded catalog. Catalog row IDs are the labels; the stored family field specifies which other rows count as siblings. See [dataset construction](datasets.md) before interpreting the families as edit-distance neighborhoods.

## Outcomes

Let `t` be the one-based rank of the target and `s` the first rank of a different item in the target family. A missing item has infinite rank. Each metric divides by **all queries in the class**, including abstentions. The same definitions apply to identifier, qualifier and description-only rows.

| Output key | Event |
|---|---|
| `hit@k` | `t <= k` (k = 1, 5). |
| `wrong@k` | `s <= k` and `s < t` (k = 1, 5). This is the wrong-sibling rate. |
| `near@k` | `s <= k` (k = 1, 5). NearMissRate@k counts a sibling anywhere in the prefix, even **after** the correct item. |
| `recall@10` | `t <= 10`. There is only one relevant item per query. |

For `[correct, sibling]`, near@5 is one and wrong@5 is zero. For `[unrelated]`, both are zero, as is hit@1. A method that never returns a result has no sibling swaps and no hits. Read both columns. `top1_outcomes` separates each method's queries into target, sibling, unrelated first result, and abstention counts. `tests/test_metrics.py` contains these examples as executable assertions.

## Which queries are in the headline?

`classes.identifier` and `classes.qualifier` are the full pools. Their subgroups overlap the full pools, not each other. The ID headline, figure and first two grid columns use only `id_recoverable`. Wrong@1 **and** hit@1 use that same denominator. `id_ocr_collision` records queries whose noisy code literally names another item. `id_separator_family` isolates families whose keys become identical if punctuation and spaces are removed: the raw literal can distinguish some of them, but a stripped query cannot. The full pools, both flagged controls and each query variant remain inspectable in the card or JSON. Recoverability is a fixture annotation, not a feature of the retriever or a guarantee of success. The score counts each generated query row, including repeated spellings and case variants. Changing their mix changes the rate.

`qualifier_lexical` and `qualifier_paraphrase` are reported separately with the same metrics. The second uses a distinguishing attribute phrase with no normalized word shared with the target description. This tests a specific set of paraphrases, not general language understanding.

## Why compare the vectors?

`make report` reads only the document matrices from each committed vector archive for the cosine comparison. For each encoder and catalog, it normalizes rows, computes one cosine per unordered pair of distinct records, and splits pairs by equal versus different family. The range quoted in the README is the smallest through largest of the four **means**, not the range of individual pairs. The [card](../results/card.md) also gives within-family minima and maxima. This describes the geometry of the catalogs; it does not prove the cause of an individual query error.

## Paired intervals

`make report` reports the observed rates and paired differences to `exact-tiered` for every method, metric and class in `results/results.json`. The JSON uses fractions; the card prints percentages and percentage-point differences. Within each dataset and query class, resample entire target families with replacement, including all their queries, then recompute query-weighted rates. Every method sees the same sampled families, so an interval on a difference is **not** the difference of two independent intervals. `bootstrap` records the seed, number of replicates and reference. `ci95` and `delta_ci95` are percentile intervals, not a significance test or multiple-comparison correction. They quantify sensitivity to the observed families, not uncertainty about a real catalog's traffic.

Each class reports `target_families`, the distinct families the bootstrap can draw in that class. The catalog can have more families. If the class targets only one family, every resample repeats the observed rate, so a zero-width interval says nothing about other families. Both the bundled report and custom `run` JSON include the `bootstrap` settings.

`file_sha256` identifies the catalog, labels and vector archive used for the measured run. `confusion` groups hit@1 and wrong@1 counts by class and construction rule; `variants` groups the same counts by query wording/noise variant. Counts are included so small denominators remain visible. `examples` takes the first qualifying query in input order for each of two contrasts. For a recoverable ID, MiniLM must return a sibling first and `exact-tiered` must return the target. For a paraphrase, `exact-tiered` must miss the target at rank one and `exact+rerank` must put it first. If no query qualifies, that example is omitted. These are illustrations of disagreement, not random samples.

## Reproduction

- `uv sync --locked` installs the offline run path. `uv run --offline idneedle-bench demo` reranks both corpora; it does not read the committed scores or train a model.
- `make report` uses the shipped vectors and rebuilds all reported numbers, cards, and both PNG variants. `uv run --offline python tools/report.py --check` checks metrics, README text, and decoded figure pixels against the checkout. The report takes the opening swap from the same first qualifying row as the demo, model facts from [pinned metadata](models.md#model-recipes), and the Python requirement from `pyproject.toml`. Keep numeric claims inside the generated README blocks.
- `make results` regenerates both labeled catalogs from the committed source slice, runs both encoders locally, and rebuilds the report. Model downloads on first use: see [models](models.md). Weights are not in Git. SQLite, NumPy and CPU kernels are runtime dependencies; exact floating-point embeddings need not be byte-identical across machines.
- For a new corpus pass both input files to `idneedle-bench run`. Mark near-siblings accurately in `family`; a broad category in that column changes the metric. This is a small-catalog, in-memory test, not a latency or throughput benchmark.

## Try an OCR-confusable pair

In the [four-item catalog](../examples/catalog.csv), `PX-72-8` and `PX-72-B` differ only in the last glyph. The [query](../examples/queries.jsonl) `PX728` drops the separators but keeps the `8`: its target is unambiguous. MiniLM ranks `PX-72-B` first; `exact-tiered` returns `PX-72-8` by normalized lookup. The IDs are constructed; the rankings are measured. No OCR engine was run.

```sh
uv run --extra models idneedle-bench run --catalog examples/catalog.csv --queries examples/queries.jsonl --out my-results
python3 -c 'import json; print(json.load(open("my-results/results.json"))["examples"]["identifier"])'
```

Once the models are cached, rerun the regression test without model downloads:

```sh
IDNEEDLE_MODEL_DIR="$HOME/.cache/idneedle-bench/models" uv run --offline --extra models pytest -q tests/test_cli.py -k cached_cpu_models
```
