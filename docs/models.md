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
| `minilm` | [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/README.md), Apache-2.0 | Quantized int8 graph. Truncate at 256 tokens; [mean of all unpadded token states](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/1_Pooling/config.json). Same recipe for queries and documents. |
| `bge` | [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5/blob/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/README.md), MIT | Full-precision graph. Truncate at 512 tokens; [first token (CLS)](https://huggingface.co/BAAI/bge-small-en-v1.5/blob/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/1_Pooling/config.json). Prefix **queries only** with `Represent this sentence for searching relevant passages: ` (one trailing space). |

### Exact files

| File at immutable revision | Bytes | SHA-256 |
| --- | ---: | --- |
| [MiniLM graph](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/onnx/model_qint8_arm64.onnx) | 23026053 | `4278337fd0ff3c68bfb6291042cad8ab363e1d9fbc43dcb499fe91c871902474` |
| [MiniLM tokenizer](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/tokenizer.json) | 466247 | `be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037` |
| [BGE graph](https://huggingface.co/BAAI/bge-small-en-v1.5/resolve/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/onnx/model.onnx) | 133093490 | `828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35` |
| [BGE tokenizer](https://huggingface.co/BAAI/bge-small-en-v1.5/resolve/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/tokenizer.json) | 711396 | `d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66` |

Verify the files locally with `find ~/.cache/idneedle-bench/models -type f -exec shasum -a 256 {} +`. The encoder checks sizes and SHA-256 before inference; URLs, digests and limits live in [`encode.py`](../src/idneedle_bench/encode.py).

### Cache contract

- A document is `id + " " + description`, in CSV order. A query is its JSONL `text` in file order. No targets, confuser annotations or query-class labels go into either model.
- Each model encodes one unpadded text at a time; a different neighboring sentence cannot affect the quantization range. Each row is a 384-dimensional float32 vector scaled to unit L2 norm. The four matrices are `minilm_docs`, `minilm_queries`, `bge_docs`, `bge_queries`; query × document dot products give cosine similarities.
- The scalar `input_sha256` covers compact, unescaped-Unicode UTF-8 JSON `[documents,queries]` with separators `(',', ':')`. It identifies the **ordered text**, not the labels or the weights. Read the archive with `numpy.load(path, allow_pickle=False)`; get the hash with `archive['input_sha256'].item()`.
- The reference run used Python 3.11, NumPy 2.4.6, [ONNX Runtime 1.32.0](https://pypi.org/project/onnxruntime/1.32.0/) with the CPU provider, and [tokenizers 0.23.3](https://pypi.org/project/tokenizers/0.23.3/) on macOS arm64. Byte-identical regeneration is checked on this setup, not promised across CPU kernels or compression-library versions. For comparing retrievers, use the committed vectors rather than mixing fresh and archived matrices.

These are two English checkpoints with different preprocessing and numerical precision. Their difference in wrong-sibling rate does not isolate a training, quantization or architecture effect, and is not an estimate for dense retrieval in general.
