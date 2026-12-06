"""Check the pair population behind the generated explanation, independent of bundled scores."""

import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("report", Path(__file__).parents[1] / "tools" / "report.py")
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def test_catalog_pair_cosines_exclude_self_and_count_each_pair_once():
    vectors = np.array([[2, 0], [1, 0], [0, 3], [-1, 0]])
    families = ["A", "A", "A", "B"]
    stats = report.pair_cosines(vectors, families)
    assert stats["siblings"] == {"pairs": 3, "mean": 0.333333, "min": 0, "max": 1}
    assert stats["other_families"] == {"pairs": 3, "mean": -0.666667, "min": -1, "max": 0}
    order = [2, 3, 0, 1]
    assert stats == report.pair_cosines(vectors[order], [families[i] for i in order])


def test_only_record_has_no_self_match_or_invented_mean():
    empty = {"pairs": 0, "min": None, "mean": None, "max": None}
    assert report.pair_cosines(np.array([[0, 1]]), ["A"]) == {"siblings": empty, "other_families": empty}
