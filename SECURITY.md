# Security

The demo reads packaged fixtures; it does not send queries anywhere. Regenerating embeddings requires network access to the pinned model sources on first use. Treat custom CSV, JSONL and NPZ inputs as local research files; use trusted files of a size that fits memory. Do not include production catalogs or credentials in a report.

The evaluator checks archive member names, declared sizes, text fingerprints, shapes and vector norms. These checks detect mistakes, not the origin of a cache. Use archives from a trusted source. Keep custom results private: the card names the catalog and the JSON can include example query text and item IDs. Use a separate output directory per run.

For a security defect, use the contact information at [boiko.ai](https://boiko.ai) rather than an issue containing sensitive data.
