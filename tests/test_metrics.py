import numpy as np
import pytest

from idneedle_bench.metrics import measure, outcomes, weights


@pytest.mark.parametrize(
    ("ranking", "expected"),
    [
        ([0, 1], [1, 1, 0, 0, 0, 1, 1]),
        ([1, 2, 0], [0, 1, 1, 1, 1, 1, 1]),
        ([2, 1], [0, 0, 0, 1, 0, 1, 0]),
        ([2], [0] * 7),
        ([], [0] * 7),
        (list(range(2, 11)) + [0], [0, 0, 0, 0, 0, 0, 1]),
        (list(range(2, 12)) + [0, 1], [0] * 7),
    ],
)
def test_outcomes(ranking, expected):
    assert outcomes(ranking, 0, ["A", "A"] + ["B"] * 10) == expected


def test_paired_resampling_keeps_clusters_and_query_weighting():
    fams = ["X", "X", "X", "Y"]
    w = weights(fams, 100)
    np.testing.assert_array_equal(w, weights(fams, 100))
    np.testing.assert_array_equal(w[:, 0], w[:, 2])
    np.testing.assert_allclose(w.sum(axis=1), 1)
    assert {round(float(v), 4) for v in w[:, -1]} == {0, 0.25, 1}


def test_recoverability_is_an_annotation_not_an_outcome():
    catalog = [{"id": "X1", "family": "X"}, {"id": "X2", "family": "X"}]
    row = {"kind": "identifier", "target": "X1", "variant": "v", "confuser_type": "suffix"}
    queries = [row | {"id_bucket": b} for b in ("recoverable", "ocr_collision", "separator_family")] + [row]
    result = measure(catalog, queries, {"exact-tiered": [[0], [1], [1], []]})["classes"]
    assert result["identifier"]["queries"] == 4  # unannotated custom rows count here only
    assert result["identifier"]["methods"]["exact-tiered"]["wrong@1"]["rate"] == 0.5
    assert result["id_recoverable"]["queries"] == 1
    assert result["id_recoverable"]["methods"]["exact-tiered"]["wrong@1"]["count"] == 0
    for k in ("id_ocr_collision", "id_separator_family"):
        assert result[k]["methods"]["exact-tiered"]["wrong@1"]["count"] == 1


def test_counts_denominators_and_delta_sign():
    cat = [{"id": "A1", "family": "A"}, {"id": "A2", "family": "A"}]
    qs = [{"kind": "qualifier", "target": "A1", "variant": "v", "confuser_type": "suffix"}] * 2
    result = measure(cat, qs, {"exact-tiered": [[], [1, 0]], "other": [[0], [0]]}, 10)
    a = result["classes"]["qualifier"]
    assert a["queries"] == 2
    assert a["top1_outcomes"]["exact-tiered"] == {"target": 0, "sibling": 1, "unrelated": 0, "abstained": 1}
    assert a["methods"]["exact-tiered"]["wrong@1"]["rate"] == 0.5
    assert a["methods"]["other"]["hit@1"]["delta_ci95"] == [1, 1]
    assert a["methods"]["exact-tiered"]["near@5"]["delta_ci95"] == [0, 0]
    assert result["confusion"]["qualifier"]["suffix"]["methods"]["exact-tiered"]["wrong@1"] == 1
    assert result["variants"]["qualifier"]["v"]["methods"]["other"]["hit@1"] == 2


def test_class_reports_target_clusters_not_items_or_catalog_families():
    catalog = [{"id": a, "family": a[0]} for a in ("X1", "X2", "Y1", "Z1")]
    row = {"kind": "identifier", "variant": "v", "confuser_type": "suffix"}
    qs = [row | {"target": t, "id_bucket": "recoverable"} for t in ("X1", "X2", "X1")]
    qs.append(row | {"target": "Y1"})
    classes = measure(catalog, qs, {"exact-tiered": [[0], [1], [1], [2]]}, 10)["classes"]
    assert classes["identifier"]["target_families"] == 2
    assert classes["id_recoverable"]["target_families"] == 1
