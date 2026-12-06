# What's in each catalog

The unit is a two-item family. The items differ by one character (substitution, insertion or deletion); each has its own attribute. The family field is searchable text and the evaluation label for a sibling, not a feature supplied to the lexical or dense methods.

## Seeded catalog

[`tools/build_data.py`](../tools/build_data.py) crosses equipment names with locations and assigns identifier stems. Each family gets one of the following rules:

| Rule | Example endings on a common stem | What changes |
|---|---|---|
| `ocr` | `-8` / `-B` | Cycles through B/8, O/0, I/1, S/5. |
| `hyphen` | `-X1` / ` X1`, or `-X1` / `-X-1` | Normalization merges two distinct labeled items. |
| `leading-zero` | `-01` / `-1` | Removing a significant zero selects the sibling. |
| `suffix` | `-K` / `-L` | One variant letter changes. |
| `superseded` | `-R2` / `-R3` | Constructed revision labels; not a claim about a real replacement. |
| `regional` | `-EU` / `-AU` | Constructed regional endings. |

A fixed seed assigns attributes to the two items and shuffles catalog and query order. Each item contributes the same number of queries to each class. Every identifier is tested literally, in lower case, without separators, with simulated noise, and in a sentence. Noise swaps the rightmost supported glyph (or drops a separator if none exists). When the noisy string is the sibling's actual ID, `ocr_collision` records that the intended target cannot be recovered from the string alone. Literal, lowercase and noisy intents remain distinct observations even if a normalization makes their strings equivalent.

A qualifier query supplies the family and one attribute, e.g. a material or mounting option. A description-only query names the item and attribute without the family code. `held_out_wording` and `held_out_qualifier` use a separate wrapper on every fifth family. These are disjoint wording templates, not a learned train/test split. No method is trained or tuned on them. Rates pool these designed query types, not sampled traffic.

## Constructed confusers on real ESCI titles

[Amazon's Shopping Queries Dataset](https://github.com/amazon-science/esci-data/tree/7916cdf6ab75a462e77f20ab40428a10923998d5) (Reddy et al., 2022) supplies the product titles. The [ESCI product mirror](https://huggingface.co/datasets/milistu/amazon-esci-data/tree/385abcc98a42982605a5785943eacbb1b43c1cfa) preserves the title, product ID and locale fields; its [dataset card](https://huggingface.co/datasets/milistu/amazon-esci-data/blob/385abcc98a42982605a5785943eacbb1b43c1cfa/README.md) names the upstream and license. Links and license checked 2026-12-06. Upstream [Apache-2.0 license](../src/idneedle_bench/data/source/ESCI-LICENSE) and [NOTICE](../src/idneedle_bench/data/source/ESCI-NOTICE) are included.

[`esci-titles.jsonl`](../src/idneedle_bench/data/source/esci-titles.jsonl) is the small derived source: row group and row within that group in the mirror's `products/test-00001-of-00002.parquet` shard, Amazon product ID, unmodified product title and the code extracted from it. [`tools/slice_esci.py`](../tools/slice_esci.py) fetches byte ranges at the pinned revision, reads only the product ID, title and locale columns in fixed row groups, and selects US titles with distinct code-like tokens. Its length, pattern and exclusion rules are heuristics, not an annotation of manufacturer-verified model numbers. Neither the source groups nor the model numbers were chosen from retrieval results. To audit the slice separately, run `uv run --with pyarrow==26.0.1 python tools/slice_esci.py /tmp/esci-titles.jsonl` and `cmp /tmp/esci-titles.jsonl src/idneedle_bench/data/source/esci-titles.jsonl`; this requires `curl` and internet access, but not a full shard download.

Each extracted code is a family stem. The generator appends the same synthetic variant endings used for the seeded catalog, retains the real title, and adds a marked inventory attribute to each item. The queries ask for those constructed variants. The description-only control removes the code and digit-bearing words from its title before adding the requested qualifier. Neither the variants nor the pack, label or bin attributes are facts about the original product. No customer queries, user identifiers, reviews, or ESCI relevance judgments are used. This is **constructed confusers on real titles**, not a leaderboard on the original ESCI task.

## Rebuild or change the experiment

```sh
uv run --locked python tools/build_data.py
uv run --offline pytest -q tests/test_data.py
```

These commands require only the committed slice; no raw parquet is downloaded. The generator prints exact item and query counts; the tests check same-seed bytes, different-seed sensitivity, each confuser edit, the four OCR pairs, balanced query classes and title provenance. For a separate seeded experiment use `python tools/build_data.py --dataset seeded --seed 99 --out /tmp/other-idneedle`. Vectors are tied to the ordered text, so re-encode before evaluating changed inputs. Authored fixtures and modifications: Apache-2.0.
