"""Single-relevant-item metrics; paired family-cluster percentile intervals."""

from collections.abc import Sequence
from typing import Any, NotRequired, TypedDict

import numpy as np

from .corpus import Row

METRICS = ("hit@1", "hit@5", "wrong@1", "wrong@5", "near@1", "near@5", "recall@10")
BOOT_SEED = 1048
BOOT_REPS = 1000
REFERENCE = "exact-tiered"


class Metric(TypedDict):
    count: int
    rate: float
    ci95: NotRequired[list[float]]
    delta_vs_exact: NotRequired[float]
    delta_ci95: NotRequired[list[float]]


def bootstrap_settings() -> dict[str, str | int]:
    return {"unit": "family", "seed": BOOT_SEED, "replicates": BOOT_REPS, "reference": REFERENCE}


def cohorts(q: Row) -> tuple[str, ...]:
    """All rows enter the full pool. Only explicitly annotated rows enter a subgroup."""
    kind = q["kind"]
    if kind == "identifier" and "id_bucket" in q:
        return kind, "id_" + q["id_bucket"]
    if kind == "qualifier" and "qualifier_mode" in q:
        return kind, "qualifier_" + q["qualifier_mode"]
    return (kind,)


def outcomes(ranking: Sequence[int], target: int, families: Sequence[str]) -> list[int]:
    gold = next((p for p, doc in enumerate(ranking[:10]) if doc == target), 10)
    sib = next((p for p, d in enumerate(ranking[:10]) if d != target and families[d] == families[target]), 10)
    return [int(b) for b in (gold < 1, gold < 5, sib < min(gold, 1), sib < min(gold, 5), sib < 1, sib < 5, gold < 10)]


def weights(families: list[str], reps: int) -> np.ndarray:
    """Row weights for resampling whole families, identical across methods."""
    _, clusters = np.unique(families, return_inverse=True)
    n = int(clusters.max()) + 1
    draws = np.random.default_rng(BOOT_SEED).multinomial(n, np.full(n, 1 / n), size=reps)
    counts = draws[:, clusters].astype(float)
    return np.asarray(counts / counts.sum(axis=1, keepdims=True))


def interval(replicates: np.ndarray) -> list[float]:
    return [float(x) for x in np.round(np.percentile(replicates, [2.5, 97.5]), 6)]


def measure(
    catalog: list[Row], queries: list[Row], rankings: dict[str, list[list[int]]], reps: int = 0
) -> dict[str, Any]:
    ids = {d["id"]: i for i, d in enumerate(catalog)}
    families = [d["family"] for d in catalog]
    targets = [ids[q["target"]] for q in queries]
    obs = {
        name: np.array([outcomes(rank, t, families) for rank, t in zip(ranks, targets, strict=True)])
        for name, ranks in rankings.items()
    }
    by_kind = {}
    confusion: dict[str, dict[str, Any]] = {}
    variants: dict[str, dict[str, Any]] = {}
    groups: dict[str, list[int]] = {}
    for i, q in enumerate(queries):
        for group in cohorts(q):
            groups.setdefault(group, []).append(i)
    for kind, idx in sorted(groups.items()):
        clusters = [families[targets[i]] for i in idx]
        w = weights(clusters, reps) if reps else None
        exact = obs[REFERENCE][idx]
        methods = {}
        for name, data in obs.items():
            x = data[idx]
            row: dict[str, Metric] = {
                m: {"count": int(v), "rate": round(float(v) / len(idx), 6)}
                for m, v in zip(METRICS, x.sum(axis=0), strict=True)
            }
            if w is not None:
                # einsum avoids starting a BLAS worker pool for small matrices.
                sample = np.einsum("rq,qm->rm", w, x)
                paired = np.einsum("rq,qm->rm", w, x - exact)
                for j, m in enumerate(METRICS):
                    row[m]["ci95"] = interval(sample[:, j])
                    row[m]["delta_vs_exact"] = round(float((x - exact)[:, j].mean()), 6)
                    row[m]["delta_ci95"] = interval(paired[:, j])
            methods[name] = row
        top1 = {}
        for name, ranks in rankings.items():
            hits = methods[name]["hit@1"]["count"]
            siblings = methods[name]["wrong@1"]["count"]
            abstained = sum(not ranks[i] for i in idx)
            top1[name] = {
                "target": hits,
                "sibling": siblings,
                "unrelated": len(idx) - hits - siblings - abstained,
                "abstained": abstained,
            }
        by_kind[kind] = {
            "queries": len(idx),
            "target_families": len(set(clusters)),
            "methods": methods,
            "top1_outcomes": top1,
        }
        for column, output in [("confuser_type", confusion), ("variant", variants)]:
            output[kind] = {}
            for tag in sorted({queries[i][column] for i in idx}):
                subset = [i for i in idx if queries[i][column] == tag]
                output[kind][tag] = {
                    "queries": len(subset),
                    "methods": {
                        name: {"wrong@1": int(x[subset, 2].sum()), "hit@1": int(x[subset, 0].sum())}
                        for name, x in obs.items()
                    },
                }
    return {
        "items": len(ids),
        "families": len(set(families)),
        "classes": by_kind,
        "confusion": confusion,
        "variants": variants,
    }
