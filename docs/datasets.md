# What's in each catalog

A sibling is another item in the same `family`. Most families are pairs of IDs one character apart (substitution, insertion or deletion). Two seeded families test a different case: the family stem is itself an orderable item. Each item has a distinct attribute.

## Seeded catalog

[`tools/build_data.py`](../tools/build_data.py) crosses equipment names with locations and assigns identifier stems. Each of the 48 equipment pairs gets one of the following rules:

| Rule | Example endings on a common stem | What changes |
|---|---|---|
| `ocr` | `-8` / `-B` | Cycles through B/8, O/0, I/1, S/5. |
| `hyphen` | `-X1` / ` X1`, or `-X1` / `-X-1` | Normalization merges two distinct labeled items. |
| `leading-zero` | `-01` / `-1` | Removing a significant zero selects the sibling. |
| `suffix` | `-K` / `-L` | One variant letter changes. |
| `superseded` | `-R2` / `-R3` | Constructed revision labels; not a claim about a real replacement. |
| `regional` | `-EU` / `-AU` | Constructed regional endings. |

The two `base_variant` families add an unsuffixed item alongside two orderable variants. One is a miniature bearing: `624` (open), `624-2Z` (shielded) and `624-2RS` (sealed). The other is a filter: `CF-72` (screen), `CF-72-P` (paper) and `CF-72-C` (carbon). For `624 with rubber seals`, the stem names a valid item but the qualifier asks for another. These are constructed examples, not manufacturer specifications. These families are not one-character pairs.

## Query fields and subsets (both catalogs)

The CSV fields are `id,family,description`. Quote descriptions containing commas. Each JSONL row has `text`, `target`, `kind`, `variant` and `confuser_type`. Both scoring and encoding reject duplicate CSV headers, extra cells and duplicate JSON keys. The seed controls attribute assignment within constructed pairs and the order of items and queries. Every item has eight queries: five identifier, two qualifier and one description-only. The repeated forms represent designed intents, not traffic frequencies.

**Identifier.** `kind=identifier` tests a literal ID, lowercase, separators dropped, simulated noise and an ID in a sentence. Noise swaps the rightmost supported glyph, otherwise removes the first hyphen. `id_bucket` partitions all five forms:

| `id_bucket` | Membership |
|---|---|
| `separator_family` | Every identifier query in a family whose IDs collide after dropping separators. This family-wide exclusion takes precedence. The literal IDs `RV-117-X1` and `RV-117 X1` are distinguishable; it is normalization, not necessarily the original string, that loses the distinction. The dropped form gets `variant=separator_collision` only when two IDs actually yield the same dropped string. |
| `ocr_collision` | Outside the separator families, the simulated noise yields a **different existing catalog ID**, including an ID in another family. The string names that item instead of the labeled target. |
| `recoverable` | All remaining identifier rows. This means neither exclusion applies, not that every retriever should succeed. `Part 624` is `unchanged_lookup`: noise could neither swap a glyph nor remove a hyphen. The attempted separator-drop for `624` is `unchanged_separator_form`; it is not counted among queries whose separators were removed. |

If two different families would generate IDs with the same separator-free, case-folded key, the builder rejects the source. Otherwise the dropped query could carry conflicting targets in the recoverable pool. This guard applies only to fixture generation; custom catalogs supply their own annotations.

**Qualifier.** Each item receives both `qualifier_mode=lexical` and `qualifier_mode=paraphrase`, with `kind=qualifier` unchanged. `qualifier` is the attribute phrase as it appears in the query; `catalog_attribute` is the corresponding wording in the target description. The lexical phrase must share at least one word with the target that appears in no sibling description. The paraphrase query consists of exactly `family + space + qualifier`. Its phrase must share **zero** words with the entire target description, including the title. For example, `twelve volts` asks for `12 V supply`; `top rack` asks for `upper warehouse shelf`. Words are Unicode alphanumeric runs after NFKC normalization and case folding; there is no stop-word removal or stemming. This rules out direct word reuse, not morphology or character-level similarities.

**Description.** `kind=description` uses title or equipment words plus the lexical phrase, without the family code. The identifier and lexical qualifier wrappers on every fifth pair are `alt_wording` and `alt_qualifier`: alternate wording, not a train/test split.

## Constructed confusers on real ESCI titles

[Amazon's Shopping Queries Dataset](https://github.com/amazon-science/esci-data/tree/7916cdf6ab75a462e77f20ab40428a10923998d5) (Reddy et al., 2022) supplies the product titles. The [ESCI product mirror](https://huggingface.co/datasets/milistu/amazon-esci-data/tree/385abcc98a42982605a5785943eacbb1b43c1cfa) preserves the title, product ID and locale fields; its [dataset card](https://huggingface.co/datasets/milistu/amazon-esci-data/blob/385abcc98a42982605a5785943eacbb1b43c1cfa/README.md) names the upstream and license. Links and license checked 2026-12-06. Upstream [Apache-2.0 license](../src/idneedle_bench/data/source/ESCI-LICENSE) and [NOTICE](../src/idneedle_bench/data/source/ESCI-NOTICE) are included.

[`esci-titles.jsonl`](../src/idneedle_bench/data/source/esci-titles.jsonl) is the small derived source: row group and row within that group in the mirror's `products/test-00001-of-00002.parquet` shard, Amazon product ID, unmodified product title and the code extracted from it. [`tools/slice_esci.py`](../tools/slice_esci.py) fetches byte ranges at the pinned revision, reads only the product ID, title and locale columns in fixed row groups, and selects US titles with distinct code-like tokens. Its length, pattern and exclusion rules are heuristics, not an annotation of manufacturer-verified model numbers. Neither the source groups nor the model numbers were chosen from retrieval results. To audit the slice separately, run `uv run --with pyarrow==26.0.1 python tools/slice_esci.py /tmp/esci-titles.jsonl` and `cmp /tmp/esci-titles.jsonl src/idneedle_bench/data/source/esci-titles.jsonl`; this requires `curl` and internet access, but not a full shard download.

Each extracted code is a family stem. The generator appends the same synthetic variant endings used for the seeded catalog, retains the real title, and adds a marked inventory attribute to each item. The queries ask for those constructed variants. The description-only control removes the code and digit-bearing words from its title before adding the requested qualifier. The variants and all warehouse attributes (bin marking, bundle size, shelf or shipping sleeve) are fictional, not claims about the original product. No customer queries, user identifiers, reviews, or ESCI relevance judgments are used. This is **constructed confusers on real titles**, not a leaderboard on the original ESCI task.

## Rebuild or change the experiment

```sh
uv run --locked python tools/build_data.py
uv run --offline pytest -q tests/test_data.py
```

These commands require only the committed slice; no raw parquet is downloaded. The generator prints exact item and query counts; the tests check same-seed bytes, different-seed sensitivity, family and mode coverage, bucket exclusions, a cross-family OCR counterexample, token overlap (including contaminated source titles), and title provenance. For a separate seeded experiment use `python tools/build_data.py --dataset seeded --seed 99 --out /tmp/other-idneedle`. Vectors are tied to the ordered text, so re-encode before evaluating changed inputs. Authored fixtures and modifications: Apache-2.0.
