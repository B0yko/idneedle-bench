# Contributing to IDNeedle

Use Python with SQLite FTS5 and [uv](https://docs.astral.sh/uv/). In a clean checkout:

```sh
uv sync --locked
make check
```

After setup the checks run offline. They cover lint, formatting, strict source types, tests and a read-only rebuild of the published outputs. No model files are required. The optional cached-model test skips without a local model directory.

For a ranking bug, include a small synthetic catalog, the intended target and the observed order. Say whether the first result is a sibling, an unrelated item or an abstention. Add a regression test that fails on the earlier behavior. Keep targets and query labels out of the retrieval features.

For an intentional result change, describe the split and denominator, compare against the original baseline and explain any changes to the paired intervals. Review the diff from `make report` separately. Don't refresh the data or download models to fix a stale report. See [method](docs/method.md), [data provenance](docs/datasets.md) and [model checks](docs/models.md).

Use synthetic examples instead of customer records. See [security](SECURITY.md) for private reports.
