"""Re-encode the bundled datasets with the pinned models and compare retrieval rankings with the committed vectors.

Byte-identical vectors are not promised across CPU kernels (docs/models.md), so this check compares what the
benchmark reports from: the ranked lists. Per dataset it reads ``catalog.csv``, ``queries.jsonl`` and the committed
``vectors.npz`` (read only), encodes the same texts again in memory with the SHA-pinned model files, ranks the queries
once with each set of vectors and compares the two rankings method by method. Shipped archives are never written; their
SHA-256 is checked again at the end.

Gates (``--gate``):

* ``stable`` (default): the scored outcomes hold and the lists are still the same lists. A query's scored outcome is
  the benchmark's own ``metrics.outcomes`` vector (hit, wrong and near at 1 and 5, recall@10). For every method and
  every query group that ``results.json`` reports, at most ``MAX_OUTCOME_CHANGE`` of the group's queries, and at least
  one, may change outcome, which bounds how far any reported rate can move. Counting changed queries, not net rate
  changes, keeps gains and losses from cancelling out. The mean top-k overlap must be at least ``MIN_OVERLAP`` and no
  committed first result may leave the fresh top-k, so lists that differ beyond the labelled items (for example
  vectors in another row order) cannot pass on unchanged outcomes.
* ``exact``: every ranked list of every method is identical, position by position ("exact ranking identity").

Exit codes: 0 gate passed, 1 gate failed, 2 the comparison could not run (stale or invalid archive, missing files).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from idneedle_bench import encode as enc
from idneedle_bench.bench import cached
from idneedle_bench.corpus import DATA, load
from idneedle_bench.metrics import METRICS, cohorts, outcomes
from idneedle_bench.rank import rank

MAX_OUTCOME_CHANGE = 0.02  # share of any query group whose scored outcome may change, at least one (stable gate)
MIN_OVERLAP = 0.90  # mean |committed top-k ∩ fresh top-k| / max(len) per method (stable gate)
EXAMPLES = 3
PERTURB_SEED = 7
GATES = ("stable", "exact")
DATASETS = ("seeded", "esci")

Vectors = dict[str, tuple[np.ndarray, np.ndarray]]


class InputError(Exception):
    """The comparison cannot run on these inputs."""


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _position(ranked: Sequence[int], depth: int) -> dict[int, int]:
    return {doc: p for p, doc in enumerate(ranked[:depth])}


def allowed_change(queries: int) -> int:
    """Most queries of a group of this size whose scored outcome may change under the stable gate."""
    return max(1, math.floor(MAX_OUTCOME_CHANGE * queries + 1e-9))


def compare(
    old: Sequence[Sequence[int]],
    new: Sequence[Sequence[int]],
    queries: Sequence[dict[str, str]],
    ids: Sequence[str],
    families: Sequence[str],
) -> dict:
    """Stability of one method: committed lists ``old`` against fresh lists ``new``, one pair per query."""
    if len(old) != len(new) or len(old) != len(queries):
        raise InputError(f"ranking lengths differ: {len(old)} committed, {len(new)} fresh, {len(queries)} queries")
    n = len(old)
    row_of = {doc_id: i for i, doc_id in enumerate(ids)}
    top1 = same_set = same_order = same_outcome = 0
    overlap_sum = 0.0
    worst, worst_top1, lost_top1 = 0, 0, 0
    counts: dict[str, dict[str, list[int]]] = {}  # group -> metric -> [queries, committed count, fresh count]
    moved: dict[str, int] = {}  # group -> queries whose scored outcome changed
    changed: list[dict] = []
    for q, (a, b) in enumerate(zip(old, new, strict=True)):
        a, b = list(a), list(b)
        depth = max(len(a), len(b))
        same_first = a[:1] == b[:1]
        top1 += same_first
        same_set += set(a) == set(b)
        same_order += a == b
        overlap_sum += len(set(a) & set(b)) / depth if depth else 1.0
        pa, pb = _position(a, depth), _position(b, depth)
        # A document missing from one list sits at position ``depth`` there (just below the cut).
        shift = max((abs(pa.get(d, depth) - pb.get(d, depth)) for d in set(a) | set(b)), default=0)
        worst = max(worst, shift)
        if a:
            first_at = pb.get(a[0], depth)
            worst_top1 = max(worst_top1, first_at)
            lost_top1 += first_at >= depth
        target = row_of[queries[q]["target"]]
        before, after = outcomes(a, target, families), outcomes(b, target, families)
        same_outcome += before == after
        for group in cohorts(queries[q]):
            moved[group] = moved.get(group, 0) + (before != after)
            per_metric = counts.setdefault(group, {m: [0, 0, 0] for m in METRICS})
            for m, x, y in zip(METRICS, before, after, strict=True):
                per_metric[m][0] += 1
                per_metric[m][1] += x
                per_metric[m][2] += y
        if a != b:
            diff_at = next((p for p, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            shown = max(3, diff_at + 1)
            changed.append(
                {
                    "query": queries[q]["text"],
                    "kind": queries[q]["kind"],
                    "first_changed": not same_first,
                    "outcome_changed": before != after,
                    "max_shift": shift,
                    "first_difference": diff_at,
                    "committed": [ids[i] for i in a[:shown]],
                    "fresh": [ids[i] for i in b[:shown]],
                }
            )
    changed.sort(key=lambda c: (not c["outcome_changed"], not c["first_changed"], -c["max_shift"]))
    drift: dict[str, dict] = {
        group: {
            "queries": next(iter(per_metric.values()))[0],
            "outcomes_changed": moved[group],
            "count_change": {m: v[2] - v[1] for m, v in per_metric.items()},
        }
        for group, per_metric in sorted(counts.items())
    }
    worst_group = max((g["outcomes_changed"] / g["queries"] for g in drift.values()), default=0.0)
    return {
        "queries": n,
        "top1_agreement": round(top1 / n, 6) if n else 1.0,
        "topk_set_agreement": round(same_set / n, 6) if n else 1.0,
        "topk_order_agreement": round(same_order / n, 6) if n else 1.0,
        "outcome_agreement": round(same_outcome / n, 6) if n else 1.0,
        "mean_topk_overlap": round(overlap_sum / n, 6) if n else 1.0,
        "worst_shift": worst,
        "worst_top1_shift": worst_top1,
        "committed_top1_lost": lost_top1,
        "worst_group_outcome_change": round(worst_group, 6),
        "changed_queries": len(changed),
        "rate_drift": drift,
        "examples": changed[:EXAMPLES],
    }


def verdict(stats: dict, gate: str) -> list[str]:
    """Reasons this method fails the gate (empty: it passes)."""
    if gate == "exact":
        changed = stats["changed_queries"]
        return [f"{changed}/{stats['queries']} ranked lists differ"] if changed else []
    reasons = []
    for group, g in stats["rate_drift"].items():
        if g["outcomes_changed"] > allowed_change(g["queries"]):
            reasons.append(
                f"{group}: scored outcome changed for {g['outcomes_changed']}/{g['queries']} queries "
                f"(allowed {allowed_change(g['queries'])})"
            )
    if stats["mean_topk_overlap"] < MIN_OVERLAP:
        reasons.append(f"mean top-k overlap {stats['mean_topk_overlap']:.3f} < {MIN_OVERLAP}")
    if stats["committed_top1_lost"]:
        reasons.append(f"{stats['committed_top1_lost']} committed first results left the fresh top-k")
    return reasons


def perturbed(vectors: Vectors, eps: float, seed: int = PERTURB_SEED) -> Vectors:
    """Each row moved by a seeded random vector of L2 norm ``eps``, then rescaled to unit norm (calibration only)."""
    rng = np.random.default_rng(seed)
    out: Vectors = {}
    for model, pair in vectors.items():
        moved = []
        for matrix in pair:
            noise = rng.standard_normal(matrix.shape)
            noise *= eps / np.linalg.norm(noise, axis=1, keepdims=True)
            rows = matrix.astype(np.float64) + noise
            moved.append((rows / np.linalg.norm(rows, axis=1, keepdims=True)).astype(np.float32))
        out[model] = (moved[0], moved[1])
    return out


def check_dataset(
    folder: Path,
    cache_dir: Path,
    gate: str,
    encoder: Callable[[list[str], list[str], Path], Vectors],
    perturb: float | None = None,
) -> dict:
    rows, queries = load(folder / "catalog.csv", folder / "queries.jsonl")
    docs = [f"{r['id']} {r['description']}" for r in rows]
    texts = [q["text"] for q in queries]
    ids = [r["id"] for r in rows]
    families = [r["family"] for r in rows]
    archive = folder / "vectors.npz"
    before = sha256(archive) if archive.is_file() else None
    old_vectors = cached(archive, docs, texts)
    new_vectors = perturbed(old_vectors, perturb) if perturb is not None else encoder(docs, texts, cache_dir)
    if set(new_vectors) != set(old_vectors):
        raise InputError(f"{folder}: fresh models {sorted(new_vectors)} differ from committed {sorted(old_vectors)}")
    for model, (d_old, q_old) in old_vectors.items():
        d_new, q_new = new_vectors[model]
        if d_new.shape != d_old.shape or q_new.shape != q_old.shape:
            raise InputError(f"{folder}: {model} fresh shapes {d_new.shape}, {q_new.shape} differ from committed")
    # Two ranking passes over the same rows and texts; the lists hold catalog row indices of this one load.
    old, new = rank(rows, texts, old_vectors), rank(rows, texts, new_vectors)
    if list(old) != list(new):
        raise InputError(f"{folder}: method sets differ: {list(old)} vs {list(new)}")
    vector_drift = {}
    for model, (d_old, q_old) in old_vectors.items():
        d_new, q_new = new_vectors[model]
        stacked_old, stacked_new = np.vstack([d_old, q_old]), np.vstack([d_new, q_new])
        cosine = np.einsum("ij,ij->i", stacked_old.astype(np.float64), stacked_new.astype(np.float64))
        vector_drift[model] = {
            "bit_identical": bool(np.array_equal(stacked_old, stacked_new)),
            "max_abs_diff": float(np.abs(stacked_old - stacked_new).max()),
            "min_row_cosine": round(float(cosine.min()), 9),
        }
    methods = {}
    for name in old:
        stats = compare(old[name], new[name], queries, ids, families)
        stats["failures"] = verdict(stats, gate)
        methods[name] = stats
    if before is not None and sha256(archive) != before:
        raise RuntimeError(f"{archive} changed during the check; it must stay read only")
    return {
        "folder": str(folder),
        "items": len(rows),
        "queries": len(texts),
        "vectors_sha256": before,
        "vector_drift": vector_drift,
        "methods": methods,
        "passed": not any(m["failures"] for m in methods.values()),
    }


def environment() -> dict:
    info: dict[str, object] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "numpy": np.__version__,
    }
    try:
        import onnxruntime

        info["onnxruntime"] = onnxruntime.__version__
    except ImportError:
        pass
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():  # integer kernels differ with these instruction sets
        text = cpuinfo.read_text(errors="replace")
        model = next((ln.split(":", 1)[1].strip() for ln in text.splitlines() if ln.startswith("model name")), "")
        flags = next((set(ln.split(":", 1)[1].split()) for ln in text.splitlines() if ln.startswith("flags")), set())
        info["cpu"] = model
        info["cpu_flags"] = sorted(flags & {"avx2", "avx512f", "avx512_vnni", "avx_vnni", "amx_int8"})
    return info


def markdown(report: dict) -> str:
    env = report["environment"]
    lines = [
        f"## Re-encode check: gate `{report['gate']}` {'passed' if report['passed'] else 'FAILED'}",
        "",
        f"Fresh vectors: {report['fresh']}.",
        "",
        "Environment: " + ", ".join(f"{k} {v}" for k, v in env.items()),
        "",
    ]
    for name, data in report["datasets"].items():
        lines += [f"### {name}: {data['items']} items, {data['queries']} queries", ""]
        for model, drift in data["vector_drift"].items():
            lines.append(
                f"- `{model}` vectors: bit-identical {drift['bit_identical']}, max abs diff {drift['max_abs_diff']:.3g}, "
                f"min row cosine {drift['min_row_cosine']:.9f}"
            )
        lines += [
            "",
            "| method | top-1 same | top-k set same | top-k order same | outcome same | worst group outcome change | "
            "mean overlap | worst shift | worst top-1 shift | verdict |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
        for method, s in data["methods"].items():
            lines.append(
                f"| {method} | {s['top1_agreement']:.1%} | {s['topk_set_agreement']:.1%} | "
                f"{s['topk_order_agreement']:.1%} | {s['outcome_agreement']:.1%} | {s['worst_group_outcome_change']:.1%} | "
                f"{s['mean_topk_overlap']:.3f} | {s['worst_shift']} | "
                f"{s['worst_top1_shift']} | {'; '.join(s['failures']) or 'ok'} |"
            )
        for method, s in data["methods"].items():
            for ex in s["examples"]:
                lines.append(
                    f"- {method}, {ex['kind']} `{ex['query']}` (first difference at position "
                    f"{ex['first_difference'] + 1}): committed {ex['committed']} -> fresh {ex['fresh']}"
                )
        lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("datasets", nargs="*", default=list(DATASETS), help="dataset folder names under --data-dir")
    parser.add_argument("--data-dir", type=Path, default=DATA, help="folder holding the dataset folders")
    parser.add_argument("--cache-dir", type=Path, default=enc.DEFAULT_CACHE, help="verified model file cache")
    parser.add_argument("--gate", choices=GATES, default="stable", help="pass condition (see module docstring)")
    parser.add_argument(
        "--perturb",
        type=float,
        metavar="EPS",
        help="calibration without models: compare against the committed vectors moved by noise of norm EPS",
    )
    parser.add_argument("--json", type=Path, help="write the full report as JSON here")
    parser.add_argument("--summary", type=Path, help="append the Markdown report here (e.g. $GITHUB_STEP_SUMMARY)")
    args = parser.parse_args(argv)
    try:
        datasets = {
            name: check_dataset(args.data_dir / name, args.cache_dir, args.gate, enc.encode, args.perturb)
            for name in args.datasets
        }
    except (InputError, OSError, ValueError, KeyError, RuntimeError) as exc:
        print(f"Re-encode check could not run: {exc}", file=sys.stderr)
        return 2
    report = {
        "gate": args.gate,
        "fresh": f"committed vectors perturbed by noise of norm {args.perturb} (calibration, no model)"
        if args.perturb is not None
        else "re-encoded in memory with the pinned model files",
        "thresholds": {"max_outcome_change": MAX_OUTCOME_CHANGE, "min_overlap": MIN_OVERLAP}
        if args.gate == "stable"
        else {},
        "environment": environment(),
        "datasets": datasets,
        "passed": all(d["passed"] for d in datasets.values()),
    }
    text = markdown(report)
    print(text)
    if args.summary:
        with args.summary.open("a", encoding="utf-8") as handle:
            handle.write(text + "\n")
    if args.json:
        args.json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
