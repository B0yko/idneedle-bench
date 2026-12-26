# Changelog

## 0.1.3 · 2026-12-26

The headline now uses a measured demo example, cohort family counts and pinned checkpoint metadata. Custom runs keep full-pool rates visible for partially annotated data and record the bootstrap settings. Scoring rejects ambiguous input fields and invalid vector caches. The fixture builder rejects normalized IDs shared across families. FTS5 case-folds both sides of a search, and an empty token vocabulary no longer stops the other retrievers. Bundled scores are unchanged.

## 0.1.2 · 2026-12-06

Compare each embedding model with two BM25 hybrids: with and without a normalized-ID field. The headline reports the stronger configuration next to literal-first lookup. The result card now measures pairwise similarity between catalog records, and both figures show correct hits alongside wrong siblings. Model weights, bundled fixtures and prior ranking definitions are unchanged.

## 0.1.1 · 2026-12-06

The headline now excludes collision controls and pairs wrong-sibling rate with hit rate. Lexical and zero-overlap paraphrased qualifiers have separate scores. Added literal-first exact lookup, a normalized-ID FTS5 baseline, fusion with each encoder, and families that list a base item beside its variants. Competing methods, cohorts and query sets changed: v0.1.0 and v0.1.1 rates are not directly comparable. Manual Ubuntu re-encoding exposed drift in the arm64 int8 MiniLM graph. This snapshot uses the same checkpoint's full-precision graph; ordinary CI and the demo still load only cached vectors.

## 0.1.0 · 2026-12-06

First benchmark snapshot. Rank a seeded identifier catalog and an ESCI-derived catalog locally with lexical, dense, hybrid and structured lookup methods. The snapshot includes labeled queries, cached CPU embeddings, the class and confuser breakdowns, and paired family-bootstrap intervals.
