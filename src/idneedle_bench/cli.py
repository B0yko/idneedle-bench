"""Offline demo and local custom-catalog evaluator."""

import argparse
import csv
import json
import sqlite3
from importlib.metadata import version
from pathlib import Path

from .bench import bundled, demo_text, evaluate, grid
from .encode import DEFAULT_CACHE
from .metrics import BOOT_REPS, bootstrap_settings
from .storage import atomic_write


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="idneedle-bench", description="Measure wrong-sibling rate in ranked catalog search."
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {version('idneedle-bench')}")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="rank both bundled catalogs from cached vectors (offline)")
    run = sub.add_parser("run", help="evaluate a catalog CSV and labeled query JSONL")
    run.add_argument("--catalog", required=True, type=Path)
    run.add_argument("--queries", required=True, type=Path)
    run.add_argument("--vectors", type=Path, help="reuse vectors.npz for these exact inputs (no model needed)")
    run.add_argument(
        "--model-dir",
        default=DEFAULT_CACHE,
        type=Path,
        help="local model directory when encoding new inputs",
    )
    run.add_argument(
        "--out", default=Path("idneedle-results"), type=Path, help="directory for results.json and card.md"
    )
    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            print(demo_text(bundled()))
            return
        scores, card = args.out / "results.json", args.out / "card.md"
        inputs = {path.resolve() for path in (args.catalog, args.queries, args.vectors) if path is not None}
        for target in (scores, card):
            if target.resolve() in inputs or target.is_symlink() or (target.exists() and not target.is_file()):
                raise ValueError(f"unsafe output path: {target}")
        result = evaluate(args.catalog, args.queries, args.vectors, args.model_dir, BOOT_REPS)
        result["bootstrap"] = bootstrap_settings()
        text = grid(result, args.catalog.name)
        args.out.mkdir(exist_ok=True, parents=True)
        with atomic_write(scores) as payload, atomic_write(card) as summary:
            payload.write((json.dumps(result, indent=2, allow_nan=False) + "\n").encode())
            summary.write(("# Wrong-sibling rate\n\n```text\n" + text + "\n```\n").encode())
        print(text)
        print(f"\nWrote {args.out}/results.json and card.md")
    except (ValueError, KeyError, OSError, ImportError, RuntimeError, csv.Error, sqlite3.Error) as exc:
        parser.exit(2, f"idneedle-bench: {exc}\n")
