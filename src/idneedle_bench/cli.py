"""Offline demo and local custom-catalog evaluator."""

import argparse
import csv
import json
import sqlite3
from pathlib import Path

from .bench import bundled, demo_text, evaluate, grid
from .encode import DEFAULT_CACHE
from .metrics import BOOT_REPS, bootstrap_settings


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="idneedle-bench", description="Measure wrong-sibling rate in ranked catalog search."
    )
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
        result = evaluate(args.catalog, args.queries, args.vectors, args.model_dir, BOOT_REPS)
        result["bootstrap"] = bootstrap_settings()
        text = grid(result, args.catalog.name)
        args.out.mkdir(exist_ok=True, parents=True)
        (args.out / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        (args.out / "card.md").write_text("# Wrong-sibling rate\n\n```text\n" + text + "\n```\n", encoding="utf-8")
        print(text)
        print(f"\nWrote {args.out}/results.json and card.md")
    except (ValueError, KeyError, OSError, ImportError, RuntimeError, csv.Error, sqlite3.Error) as exc:
        parser.exit(2, f"idneedle-bench: {exc}\n")
