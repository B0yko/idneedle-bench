"""Check the pair population and the data sources behind the generated README."""

import importlib.util
import json
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from idneedle_bench import encode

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


def snapshot():
    return json.loads((report.ROOT / "results/results.json").read_text())["datasets"]


def test_tie_policy_only_changes_equal_fusion_scores():
    from idneedle_bench.rank import _rrf

    order = np.array([1, 0], dtype=np.int64)
    lexical = [(0, 3.0), (1, 1.0)]
    dense = [(1, 5.0), (0, 2.0)]
    assert _rrf([lexical, dense], order, 1) == [1]
    assert _rrf([lexical, dense], order, 1, lexical_ties=True) == [0]
    assert _rrf([lexical, [(1, 5.0)]], order, 1, lexical_ties=True) == [1]
    assert _rrf([[], dense], order, 1, lexical_ties=True) == [1]


def test_finding_uses_computed_tie_sensitivity():
    data = snapshot()
    data["seeded"]["lexical_tie_wrong"] = {"bge": 0.123, "minilm": 0.321}
    finding = report.finding(data)
    assert "12.3% (BGE)" in finding and "32.1% (MiniLM)" in finding


def test_opening_uses_measured_examples_and_target_families():
    data = snapshot()
    data["seeded"]["examples"]["identifier"] = {
        "query": "fixture",
        "target": "fixture-8",
        "first": {"minilm": "fixture-B", "exact-tiered": "fixture-8"},
    }
    data["seeded"]["classes"]["id_recoverable"]["target_families"] = 23
    intro = report.finding(data)
    assert all(f"`{code}`" in intro for code in ("fixture", "fixture-8", "fixture-B"))
    assert "23 target families" in intro
    data["seeded"]["examples"].clear()
    assert "fixture" not in report.finding(data)


def test_finding_uses_counts_and_family_intervals_from_the_same_cohort():
    data = snapshot()
    cohort = data["seeded"]["classes"]["id_recoverable"]
    cohort["queries"] = 20
    cohort["methods"]["minilm"]["wrong@1"].update(count=3, rate=0.15, ci95=[0.01, 0.29])
    assert "| MiniLM | 15.0% (3/20) [1.0%, 29.0%]" in report.finding(data)


@pytest.mark.parametrize("markers", ["", "ES", "SS", "SEE", "SESE"])
def test_malformed_readme_markers_fail_clearly(markers):
    text = markers.replace("S", "<!-- demo:start -->").replace("E", "<!-- demo:end -->")
    with pytest.raises(SystemExit, match="markers for demo"):
        report.insert("demo", "fresh", text)


def test_model_claims_cannot_survive_a_revision_change(monkeypatch):
    monkeypatch.setitem(encode._SPECS, "minilm", replace(encode._SPECS["minilm"], revision="unverified"))
    with pytest.raises(ValueError, match="minilm"):
        report.finding(snapshot())


def test_model_summary_tracks_metadata_without_network(tmp_path, monkeypatch):
    metadata = json.loads((report.ROOT / "docs/model-metadata.json").read_text())
    metadata["bge"].update(safetensors_f32=12_345_678, weights_date="2001-02-03")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/model-metadata.json").write_text(json.dumps(metadata))
    monkeypatch.setattr(report, "ROOT", tmp_path)
    assert "12.3M parameters, 2001" in report.model_summary()


def test_generator_checks_download_size_against_asset_pins(monkeypatch):
    model = encode._SPECS["bge"]
    graph = replace(model.graph, size=model.graph.size + 10_000_000)
    monkeypatch.setitem(encode._SPECS, "bge", replace(model, graph=graph))
    monkeypatch.setattr(sys, "argv", ["report.py", "--check"])
    with pytest.raises(SystemExit, match="Stale outputs: README.md"):
        report.main()


def test_markdown_emphasis_cannot_hide_a_manual_result():
    source = (report.ROOT / "README.md").read_text()
    with pytest.raises(SystemExit, match="outside generated"):
        report.render_readme(source + "\nAccuracy: _96%_.\n", snapshot())


def test_generator_rejects_hand_entered_scores_outside_blocks(tmp_path, monkeypatch):
    for folder in ("results", "docs"):
        shutil.copytree(report.ROOT / folder, tmp_path / folder)
    shutil.copy(report.ROOT / "pyproject.toml", tmp_path)
    readme = (report.ROOT / "README.md").read_text()
    (tmp_path / "README.md").write_text(readme + "\nLookup hit 99% of queries.\n")
    monkeypatch.setattr(report, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["report.py", "--check"])
    with pytest.raises(SystemExit, match="outside generated"):
        report.main()
