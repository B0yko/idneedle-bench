# Embedding baselines

The benchmark scores the bundled catalogs from `vectors.npz`. The demo and tests need neither model weights nor an inference runtime. To regenerate the vectors from a source checkout, run:

```sh
uv run --locked --extra models python -m idneedle_bench.encode
```

This writes `vectors.npz` next to `catalog.csv` and `queries.jsonl` in each of `src/idneedle_bench/data/{seeded,esci}`. To regenerate just one, pass its directory as a positional argument. The first run downloads only the four files below to `~/.cache/idneedle-bench/models/<key>/<revision>/` (override with `--cache-dir DIR`). On later runs the encoder verifies the local files and does not contact the model host. A damaged file is reported by path; remove that one file and rerun. The downloader reserves 3 GiB of free space. There is no PyTorch, GPU, remote inference, or upload of catalog/query text.

## Model recipes

Cards, ONNX graphs and tokenizer revisions verified 2026-12-06. Each graph comes directly from its model publisher, not a third-party conversion. The archive contains vectors, not weights.

| Key | Model and weight license | Encoding |
| --- | --- | --- |
| `minilm` | [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/README.md), Apache-2.0 | Full-precision graph. Truncate at 256 tokens; [mean of all unpadded token states](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/1_Pooling/config.json). Same recipe for queries and documents. |
| `bge` | [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5/blob/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/README.md), MIT | Full-precision graph. Truncate at 512 tokens; [first token (CLS)](https://huggingface.co/BAAI/bge-small-en-v1.5/blob/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/1_Pooling/config.json). Prefix **queries only** with `Represent this sentence for searching relevant passages: ` (one trailing space). |

Both return 384-dimensional vectors. The README uses a small [metadata snapshot](model-metadata.json) checked on 2026-12-25. For each pinned revision, `safetensors_f32` is the publisher's `safetensors.parameters.F32` count. This counts floating-point parameters in the checkpoint, not initializers in the exported ONNX graph. The year comes from `pytorch_model.bin`'s `lastCommit.date` at the cited weight upload, not the Hub repository creation date or the ONNX export date.

Sources: [MiniLM counts](https://huggingface.co/api/models/sentence-transformers/all-MiniLM-L6-v2/revision/1110a243fdf4706b3f48f1d95db1a4f5529b4d41?expand=safetensors&expand=sha&expand=createdAt), [MiniLM weights](https://huggingface.co/api/models/sentence-transformers/all-MiniLM-L6-v2/tree/2cfdf1ac2b3fc894d8239133174385c0baed9a17?expand=true); [BGE counts](https://huggingface.co/api/models/BAAI/bge-small-en-v1.5/revision/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a?expand=safetensors&expand=sha&expand=createdAt), [BGE weights](https://huggingface.co/api/models/BAAI/bge-small-en-v1.5/tree/9b09f79fe618f3969e13e52f12c01de64145ebc0?expand=true). The offline report checks model IDs and revision hashes against [the encoder pins](../src/idneedle_bench/encode.py). Update the snapshot from those API fields when repinning a checkpoint. Download size sums the pinned tokenizers and graphs, not the checkpoint parameter counts.

### Exact files

| File at immutable revision | Bytes | SHA-256 |
| --- | ---: | --- |
| [MiniLM graph](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/onnx/model.onnx) | 90405214 | `6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452` |
| [MiniLM tokenizer](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/tokenizer.json) | 466247 | `be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037` |
| [BGE graph](https://huggingface.co/BAAI/bge-small-en-v1.5/resolve/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/onnx/model.onnx) | 133093490 | `828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35` |
| [BGE tokenizer](https://huggingface.co/BAAI/bge-small-en-v1.5/resolve/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/tokenizer.json) | 711396 | `d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66` |

Verify the files locally with `find ~/.cache/idneedle-bench/models -type f -exec shasum -a 256 {} +`. The encoder checks sizes and SHA-256 before inference; URLs, digests and limits live in [`encode.py`](../src/idneedle_bench/encode.py).

### Cache contract

- A document is `id + " " + description`, in CSV order. A query is its JSONL `text` in file order. No targets, confuser annotations or query-class labels go into either model.
- Each model encodes one unpadded text at a time. Each row is a 384-dimensional float32 vector scaled to unit L2 norm. The four matrices are `minilm_docs`, `minilm_queries`, `bge_docs`, `bge_queries`; query × document dot products give cosine similarities.
- The scalar `input_sha256` covers compact, unescaped-Unicode UTF-8 JSON `[documents,queries]` with separators `(',', ':')`. It identifies the **ordered text**, not the labels or the weights. The cache reader checks the row counts, dimension, float32 dtype and unit norms (absolute tolerance `1e-6`). These checks cannot authenticate which encoder produced a well-formed matrix. Read the archive with `numpy.load(path, allow_pickle=False)`; get the hash with `archive['input_sha256'].item()`.
- The reference run used Python 3.11, NumPy 2.4.6, [ONNX Runtime 1.32.0](https://pypi.org/project/onnxruntime/1.32.0/) with the CPU provider, and [tokenizers 0.23.3](https://pypi.org/project/tokenizers/0.23.3/) on macOS arm64. Byte-identical regeneration is checked on this setup, not promised across CPU kernels or compression-library versions. For comparing retrievers, use the committed vectors rather than mixing fresh and archived matrices.

These are two English checkpoints with different preprocessing. Their difference in wrong-sibling rate does not isolate a training, quantization or architecture effect, and is not an estimate for dense retrieval in general.

## Re-encoding check

Byte-identical vectors are only checked on the reference setup, so a second machine is checked by what the benchmark reports from: the ranked lists. [`tools/check_reencode.py`](../tools/check_reencode.py) reads each bundled dataset and its committed `vectors.npz`, re-encodes the same texts **in memory** with the pinned files above, ranks the queries once with the committed vectors and once with the fresh ones, and compares the two rankings method by method. It never writes an archive: it checks each `vectors.npz` SHA-256 again at the end, and stops with exit code 2 before any encoding if an archive no longer matches its catalog and query text or row order (the `input_sha256` above), because rankings of other texts cannot be compared.

```sh
uv run --locked --extra models python tools/check_reencode.py              # default gate: stable
uv run --locked --extra models python tools/check_reencode.py --gate exact # identical ranked lists only
```

**In CI** it is the `reencode` job of the `benchmark` workflow. It runs only when someone starts the workflow by hand (Actions, "Run workflow", inputs `reencode` and `gate`), on `ubuntu-latest`. Pushes and pull requests never run it and never load a model. It writes the report to the job summary, prints the JSON report, and fails if anything under `src/idneedle_bench/data` changed.

**What it reports**, per dataset and method:

| Column | Meaning |
| --- | --- |
| top-1 same | queries whose first result is the same item |
| top-k set same / order same | queries whose top 10 holds the same items / the same items in the same order |
| outcome same | queries whose scored outcome is unchanged: the `metrics.outcomes` vector (hit, wrong and near at 1 and 5, recall@10) computed from the positions of the target and of its first sibling |
| worst group outcome change | the largest share of changed outcomes in any query group that `results.json` reports |
| mean overlap | mean of shared top-10 items / list length |
| worst shift, worst top-1 shift | the largest position change of any listed item (an item missing from one list counts as just below the cut), and of the committed first result |

It also reports, per model, whether the fresh matrices are bit-identical, the largest element difference and the lowest row cosine to the committed vectors, plus the Python, NumPy, ONNX Runtime and CPU of the run (on Linux, the CPU's `avx2`, `avx512f`, `avx512_vnni`, `avx_vnni` and `amx_int8` flags), and up to three changed queries per method with both lists through their first difference (at least the top 3).

**Gates.**

- `exact` passes only if every ranked list of every method is identical, position by position. Use it to claim exact ranking identity.
- `stable` (default) allows up to `max(1, floor(0.02 × group size))` changed query outcomes per method and group. It also requires mean top-10 overlap of at least 0.90 and every committed first result to stay in the fresh top 10. Passing this gate is not proof of identical rankings.

Why `stable` is the default and why these numbers:

- Exact identity is not guaranteed across CPUs. v0.1.0 used MiniLM’s arm64 int8 graph. When tested on the v0.1.1 fixture in [the first Ubuntu re-encoding run](https://github.com/B0yko/idneedle-bench/actions/runs/47672454889), only 78.2% of its seeded first results agreed with the arm64 reference. v0.1.1 therefore uses the publisher's full-precision graph at the same revision, rather than weakening the stability gate. Small floating-point changes can still reorder near-ties.
- The gate counts queries whose outcome changed, not net rate changes, so a query that gains a hit cannot hide one that loses it. Any reported rate in a group can then move by at most the share the gate allows.
- The tolerance is an engineering check, not a confidence interval: allow a small shift in the large groups without requiring every item in a small control group to be unchanged. The one-query allowance can be a substantial fraction of a small group; read the actual counts in the report.
- The overlap and first-result conditions catch lists that differ beyond the labelled items. Vectors whose rows are in another order, for example, fail them even where the scored outcomes happen to match (`tests/test_reencode.py`).

**Calibration without a model.** `--perturb EPS` replaces the fresh encoding with the committed vectors, each row moved by a seeded random vector of norm `EPS` and rescaled to unit length. This shows how much drift the gate tolerates:

```sh
uv run --locked python tools/check_reencode.py --perturb 0.003
uv run --locked python tools/check_reencode.py --perturb 0.01
```

Perturbation is a sensitivity test; it is not evidence that a different CPU reproduced the experiment. The manual workflow runs the real encoders, never the perturbation mode.
