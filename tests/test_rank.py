"""Tests of idneedle_bench.rank: every retriever, the shared contract, and the exact-column guards."""

from __future__ import annotations

import hashlib
import time

import numpy as np
import pytest

from idneedle_bench.rank import RRF_K, normalize_id, rank, retriever_names

# ---------------------------------------------------------------------------------------------------------------------
# Fixtures


def _row(id_: str, family: str, description: str) -> dict[str, str]:
    return {"id": id_, "family": family, "description": description}


CATALOG = [
    _row("AX-104-8", "AX-104", "centrifugal pump 24 V cast iron housing"),
    _row("AX-104-B", "AX-104", "centrifugal pump 12 V cast iron housing"),
    _row("AX-104-S", "AX-104", "centrifugal pump 24 V stainless steel housing"),
    _row("AX-1045", "AX-1045", "booster pump 230 V brass housing"),
    _row("KV-220", "KV-220", "solenoid valve normally closed 1/2 inch"),
    _row("KV-220-EU", "KV-220", "solenoid valve normally closed 1/2 inch EU plug"),
    _row("RT-0815", "RT-815", "temperature relay 0 to 120 C"),
    _row("ZX-9", "ZX-9", "cable gland M20 nylon"),
]


def _embed(texts: list[str], dim: int = 48, seed: int = 7) -> np.ndarray:
    """Deterministic stand-in embedding: hashed word and character-trigram counts through a seeded projection."""
    rng = np.random.default_rng(seed)
    proj = rng.standard_normal((4096, dim)).astype(np.float32)
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for n, text in enumerate(texts):
        low = text.lower()
        feats = low.split() + [low[i : i + 3] for i in range(len(low) - 2)]
        for f in feats:
            out[n] += proj[int.from_bytes(hashlib.sha256(f.encode()).digest()[:4], "big") % 4096]
    return out


def _vectors(catalog: list[dict[str, str]], texts: list[str], keys=("mini", "bge")):
    docs = [f"{r['id']} {r['description']}" for r in catalog]
    return {key: (_embed(docs, seed=s), _embed(texts, seed=s)) for s, key in enumerate(keys, start=1)}


def _ids(catalog: list[dict[str, str]], ranked: list[int]) -> list[str]:
    return [catalog[i]["id"] for i in ranked]


QUERIES = [
    "AX-104-8",
    "ax1048",
    "AX 104 8 pump",
    "AX-104 for 24 V",
    "the stainless version of AX-104",
    "AX-1O4-8",  # OCR noise: O for 0
    "solenoid valve with EU plug",
    "KV-220-EU",
    "RT-0815 relay",
    "nothing like this exists",
    "",
    "!!! ---",
]


# ---------------------------------------------------------------------------------------------------------------------
# Shared contract


def test_output_keys_and_order():
    texts = QUERIES
    out = rank(CATALOG, texts, _vectors(CATALOG, texts))
    assert list(out) == ["fts5", "bm25s", "ngram", "mini", "bge", "rrf", "exact", "exact+rerank"]
    assert list(out) == retriever_names(["mini", "bge"])


def test_without_vectors_only_label_free_lexical_and_exact():
    out = rank(CATALOG, QUERIES, {})
    assert list(out) == ["fts5", "bm25s", "ngram", "exact"]


def test_lists_are_unique_in_range_and_at_most_k():
    texts = QUERIES
    for k in (1, 3, 10):
        out = rank(CATALOG, texts, _vectors(CATALOG, texts), k=k)
        for name, lists in out.items():
            assert len(lists) == len(texts), name
            for ranked in lists:
                assert all(isinstance(i, int) for i in ranked), name
                assert len(ranked) == len(set(ranked)) <= k, name
                assert all(0 <= i < len(CATALOG) for i in ranked), name


def test_depth_reaches_k_when_enough_genuine_matches():
    catalog = [_row(f"PN-{n:03d}", "PN", f"widget part number {n}") for n in range(40)]
    texts = ["widget"]
    out = rank(catalog, texts, _vectors(catalog, texts), k=10)
    for name in ("fts5", "bm25s", "ngram", "mini", "rrf"):
        assert len(out[name][0]) == 10, name
    out = rank(catalog, texts, {}, k=25)
    assert len(out["fts5"][0]) == 25


def test_empty_and_symbol_only_queries_return_nothing_lexically():
    out = rank(CATALOG, ["", "!!! ---"], {})
    for name in ("fts5", "bm25s", "ngram", "exact"):
        assert out[name] == [[], []], name


def test_lexical_retrievers_never_pad_with_zero_score_documents():
    out = rank(CATALOG, ["gland"], {})
    assert _ids(CATALOG, out["fts5"][0]) == ["ZX-9"]
    assert _ids(CATALOG, out["bm25s"][0]) == ["ZX-9"]
    assert _ids(CATALOG, out["ngram"][0]) == ["ZX-9"]


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_rankings_do_not_depend_on_catalog_row_order(seed):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(CATALOG))
    shuffled = [CATALOG[i] for i in perm]
    texts = QUERIES
    vec = _vectors(CATALOG, texts)
    vec_shuffled = {key: (d[perm], q) for key, (d, q) in vec.items()}
    a = rank(CATALOG, texts, vec)
    b = rank(shuffled, texts, vec_shuffled)
    for name in a:
        for qa, qb in zip(a[name], b[name], strict=True):
            assert _ids(CATALOG, qa) == _ids(shuffled, qb), name


def test_row_order_invariance_on_a_confuser_heavy_catalog():
    rng = np.random.default_rng(11)
    words = ["pump", "valve", "relay", "gland", "stainless", "brass", "24", "V", "12", "V", "housing", "seal"]
    suffixes = ("-8", "-B", "-S", "8", "-EU", "-0", "-O", "-1", "-I", " 5")
    catalog = [
        _row(f"{fam}{s}", fam, " ".join(rng.choice(words, 6)))
        for fam in (f"Q{x:02d}-104" for x in range(30))
        for s in suffixes
    ]
    texts = [r["id"] for r in catalog[::3]] + [f"{r['family']} {' '.join(rng.choice(words, 3))}" for r in catalog[::7]]
    vec = {"m": (rng.standard_normal((len(catalog), 16)), rng.standard_normal((len(texts), 16)))}
    perm = rng.permutation(len(catalog))
    shuffled = [catalog[i] for i in perm]
    a = rank(catalog, texts, vec)
    b = rank(shuffled, texts, {"m": (vec["m"][0][perm], vec["m"][1])})
    for name in a:
        assert [_ids(catalog, r) for r in a[name]] == [_ids(shuffled, r) for r in b[name]], name


def test_exact_ties_use_the_neutral_hash_key_not_the_id_order():
    # identical descriptions and IDs of equal length: every lexical score ties
    catalog = [_row(f"QQ-{c}", "QQ", "spare filter") for c in "ABCDEFGH"]
    expected = sorted((r["id"] for r in catalog), key=lambda s: hashlib.sha256(s.encode()).digest())
    out = rank(catalog, ["spare filter", "QQ"], {})
    assert _ids(catalog, out["fts5"][0]) == expected
    assert _ids(catalog, out["bm25s"][0]) == expected
    assert _ids(catalog, out["exact"][1]) == expected
    assert expected != sorted(expected)  # the neutral key differs from the plain ID order here


# ---------------------------------------------------------------------------------------------------------------------
# Lexical retrievers


def test_fts5_and_bm25s_keep_single_character_tokens():
    out = rank(CATALOG, ["AX-104-8"], {})
    assert _ids(CATALOG, out["fts5"][0])[0] == "AX-104-8"
    assert _ids(CATALOG, out["bm25s"][0])[0] == "AX-104-8"


def test_fts5_query_syntax_cannot_break_out():
    out = rank(CATALOG, ['pump" OR NEAR(', "AND OR NOT", "col:pump"], {})
    assert out["fts5"][0]  # quoted terms: no syntax error, still a match on "pump"
    assert out["fts5"][1] == []
    assert out["fts5"][2]


def test_bm25_misses_hyphen_dropped_ids_but_ngram_finds_them():
    out = rank(CATALOG, ["ax1048"], {})
    assert out["fts5"] == [[]]
    assert out["bm25s"] == [[]]
    assert out["ngram"][0]
    assert _ids(CATALOG, out["ngram"][0])[0].startswith("AX-104")


# ---------------------------------------------------------------------------------------------------------------------
# Dense retrievers and fusion


def test_dense_cosine_ordering_and_zero_query_abstains():
    catalog = CATALOG[:3]
    docs = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float32)
    queries = np.array([[2.0, 0.1], [0.0, 0.0]], dtype=np.float32)
    out = rank(catalog, ["a", "b"], {"toy": (docs, queries)})
    assert _ids(catalog, out["toy"][0]) == ["AX-104-8", "AX-104-S", "AX-104-B"]
    assert out["toy"][1] == []


def test_first_vector_key_is_primary_for_fusion_and_rerank():
    texts = ["AX-104 for 24 V"]
    vec = _vectors(CATALOG, texts)
    swapped = {"bge": vec["bge"], "mini": vec["mini"]}
    a = rank(CATALOG, texts, vec)
    b = rank(CATALOG, texts, swapped)
    assert a["mini"] == b["mini"] and a["bge"] == b["bge"]
    only_mini = rank(CATALOG, texts, {"mini": vec["mini"]})
    only_bge = rank(CATALOG, texts, {"bge": vec["bge"]})
    assert a["rrf"] == only_mini["rrf"] and b["rrf"] == only_bge["rrf"]
    assert a["exact+rerank"] == only_mini["exact+rerank"]
    assert b["exact+rerank"] == only_bge["exact+rerank"]


def test_rrf_equal_weights_by_hand():
    fillers = [(f"F{n}", f"filler {n}") for n in range(4)]  # keeps the IDF of "alpha" above FTS5's clamp
    pairs = [("D0", "alpha beta"), ("D1", "alpha"), ("D2", "gamma"), *fillers]
    catalog = [_row(n, "", d) for n, d in pairs]
    # FTS5 for "alpha": D1 (shorter) then D0; dense: D2, D0, D1, then the fillers
    docs = np.array([[0.6, 0.8], [0.0, 1.0], [1.0, 0.0]] + [[-1.0, -0.1 * n] for n in range(4)], dtype=np.float32)
    queries = np.array([[1.0, 0.0]], dtype=np.float32)
    out = rank(catalog, ["alpha"], {"toy": (docs, queries)})
    assert _ids(catalog, out["fts5"][0]) == ["D1", "D0"]
    assert _ids(catalog, out["toy"][0])[:3] == ["D2", "D0", "D1"]
    fused = {
        "D0": 1 / (RRF_K + 2) + 1 / (RRF_K + 2),
        "D1": 1 / (RRF_K + 1) + 1 / (RRF_K + 3),
        "D2": 1 / (RRF_K + 1),
    }
    assert _ids(catalog, out["rrf"][0])[:3] == sorted(fused, key=lambda d: -fused[d]) == ["D1", "D0", "D2"]


def test_fts5_keeps_matches_of_very_common_terms():
    # "pump" is in 3 of 4 documents: FTS5 clamps its IDF to 1e-6, the matches must still come back
    catalog = [_row(f"P-{n}", "P", "pump") for n in range(3)] + [_row("V-1", "V", "valve")]
    out = rank(catalog, ["pump"], {})
    assert sorted(_ids(catalog, out["fts5"][0])) == ["P-0", "P-1", "P-2"]


def test_rrf_gives_tied_component_scores_the_same_rank():
    catalog = [_row(n, "", "same text") for n in ("T1", "T2")]
    docs = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    queries = np.array([[1.0, 0.0]], dtype=np.float32)
    out = rank(catalog, ["same"], {"toy": (docs, queries)})
    # both tie in both lists, so both fused scores are equal and the neutral key decides
    expected = sorted(["T1", "T2"], key=lambda s: hashlib.sha256(s.encode()).digest())
    assert _ids(catalog, out["rrf"][0]) == expected


# ---------------------------------------------------------------------------------------------------------------------
# Exact column


def test_normalize_id():
    assert normalize_id("ax 104-8") == normalize_id("AX-104-8") == normalize_id("AX1048") == "ax1048"
    assert normalize_id("RT-0815") != normalize_id("RT-815")  # leading zeros are kept
    assert normalize_id("AX-1O4") != normalize_id("AX-104")  # OCR look-alikes are kept


@pytest.mark.parametrize("query", ["AX-104-8", "ax1048", "AX 104 8 pump", "ax-104 8", "where is AX104-8?"])
def test_exact_full_id_variants(query):
    out = rank(CATALOG, [query], {})
    assert _ids(CATALOG, out["exact"][0]) == ["AX-104-8"]


def test_exact_family_when_no_full_id():
    out = rank(CATALOG, ["AX-104 for 24 V"], {})
    assert sorted(_ids(CATALOG, out["exact"][0])) == ["AX-104-8", "AX-104-B", "AX-104-S"]


def test_exact_abstains_without_id_or_family():
    out = rank(CATALOG, ["AX-1O4-8", "solenoid valve with EU plug", "AX1O4"], {})
    assert out["exact"] == [[], [], []]


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("XAX-104-8", []),  # ID and family inside a longer token on the left: no match at all
        ("AX1048X", []),  # ID inside a longer token on the right
        ("AX1045 9", ["AX-1045"]),  # "AX10459" is no key; AX-1045 alone is
        ("AX-104-89", ["AX-104-8", "AX-104-B", "AX-104-S"]),  # not the ID AX-104-8: only the family stem matches
    ],
)
def test_exact_does_not_match_ids_inside_other_tokens(query, expected):
    out = rank(CATALOG, [query], {})
    assert sorted(_ids(CATALOG, out["exact"][0])) == expected


def test_exact_family_stem_does_not_match_inside_another_id():
    catalog = [_row("AX-10-1", "AX-10", "small pump"), _row("AX-104-8", "AX-104", "big pump")]
    out = rank(catalog, ["AX-104-8", "AX-104 big", "AX1048", "AX-10 small"], {})
    assert _ids(catalog, out["exact"][0]) == ["AX-104-8"]
    assert _ids(catalog, out["exact"][1]) == ["AX-104-8"]
    assert _ids(catalog, out["exact"][2]) == ["AX-104-8"]
    assert _ids(catalog, out["exact"][3]) == ["AX-10-1"]


def test_exact_ax1045_is_not_family_ax104():
    out = rank(CATALOG, ["AX-1045 manual"], {})
    assert _ids(CATALOG, out["exact"][0]) == ["AX-1045"]


def test_exact_longest_match_wins():
    out = rank(CATALOG, ["KV-220-EU", "KV 220 EU", "KV-220 spare"], {})
    assert _ids(CATALOG, out["exact"][0]) == ["KV-220-EU"]
    assert _ids(CATALOG, out["exact"][1]) == ["KV-220-EU"]
    assert _ids(CATALOG, out["exact"][2]) == ["KV-220"]


def test_exact_longer_family_beats_shorter_id():
    catalog = [
        _row("AX-104", "AX-104", "base pump"),
        _row("AX-104-S-1", "AX-104-S", "stainless pump one"),
        _row("AX-104-S-2", "AX-104-S", "stainless pump two"),
    ]
    out = rank(catalog, ["AX-104-S for 24 V", "AX-104 for 24 V"], {})
    assert sorted(_ids(catalog, out["exact"][0])) == ["AX-104-S-1", "AX-104-S-2"]
    assert _ids(catalog, out["exact"][1]) == ["AX-104"]


def test_exact_family_with_leading_zero_differs_from_id():
    # RT-0815 is the ID, its family stem is RT-815: each is found by its own literal form
    out = rank(CATALOG, ["RT-0815", "RT-815 relay"], {})
    assert _ids(CATALOG, out["exact"][0]) == ["RT-0815"]
    assert _ids(CATALOG, out["exact"][1]) == ["RT-0815"]


def test_exact_ambiguous_normalised_ids_return_all_in_neutral_order():
    catalog = [
        _row("AX-1048", "AX", "pump one"),
        _row("AX-104-8", "AX-104", "pump two"),
        _row("AX 104 8", "AX-104", "pump three"),
    ]
    expected = sorted((r["id"] for r in catalog), key=lambda s: hashlib.sha256(s.encode()).digest())
    out = rank(catalog, ["AX-104-8"], {})
    assert _ids(catalog, out["exact"][0]) == expected
    out_rev = rank(catalog[::-1], ["AX-104-8"], {})
    assert _ids(catalog[::-1], out_rev["exact"][0]) == expected


def test_exact_several_ids_in_one_query():
    out = rank(CATALOG, ["replace AX-104-8 with AX-104-S"], {})
    assert sorted(_ids(CATALOG, out["exact"][0])) == ["AX-104-8", "AX-104-S"]


# ---------------------------------------------------------------------------------------------------------------------
# Exact column with dense rerank


def test_rerank_orders_family_by_primary_dense_scores():
    catalog = CATALOG[:3]
    docs = np.array([[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]], dtype=np.float32)
    queries = np.array([[0.0, 1.0]], dtype=np.float32)
    out = rank(catalog, ["AX-104 at 12 V"], {"toy": (docs, queries)})
    assert _ids(catalog, out["exact+rerank"][0]) == ["AX-104-B", "AX-104-S", "AX-104-8"]


def test_rerank_breaks_ambiguous_normalised_ids_by_dense():
    catalog = [_row("AX-1048", "AX", "pump one"), _row("AX-104-8", "AX-104", "pump two"), _row("ZZ-1", "ZZ", "x")]
    docs = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    queries = np.array([[0.0, 1.0]], dtype=np.float32)
    out = rank(catalog, ["AX-104-8"], {"toy": (docs, queries)})
    assert _ids(catalog, out["exact+rerank"][0]) == ["AX-104-8", "AX-1048"]  # ZZ-1 is not a candidate


def test_rerank_falls_back_to_dense_without_id_or_family():
    texts = ["AX-1O4-8", "solenoid valve with EU plug", "", "AX-104-8"]
    out = rank(CATALOG, texts, _vectors(CATALOG, texts))
    assert out["exact"][:3] == [[], [], []]
    assert out["exact+rerank"][:3] == out["mini"][:3]
    assert _ids(CATALOG, out["exact+rerank"][3]) == ["AX-104-8"]


# ---------------------------------------------------------------------------------------------------------------------
# Validation and speed


@pytest.mark.parametrize(
    ("catalog", "vectors", "message"),
    [
        ([_row("A-1", "A", "x"), _row("A-1", "A", "y")], {}, "duplicate id"),
        ([{"id": "A-1", "family": "A"}], {}, "description"),
        ([_row(" ", "A", "x")], {}, "empty id"),
        ([_row("A-1", "A", "x")], {"exact": (np.ones((1, 2)), np.ones((1, 2)))}, "collides"),
        ([_row("A-1", "A", "x")], {"m": (np.ones((2, 2)), np.ones((1, 2)))}, "do not match"),
        ([_row("A-1", "A", "x")], {"m": (np.ones((1, 2)), np.ones((1, 3)))}, "dimensions"),
        ([_row("A-1", "A", "x")], {"m": (np.full((1, 2), np.nan), np.ones((1, 2)))}, "non-finite"),
        ([_row("A-1", "A", "x")], {"m": np.ones((1, 2))}, "tuple"),
    ],
)
def test_validation_errors(catalog, vectors, message):
    with pytest.raises(ValueError, match=message):
        rank(catalog, ["q"], vectors)


@pytest.mark.parametrize("k", [0, -1, 2.5, True])
def test_bad_k(k):
    with pytest.raises(ValueError, match="k must be"):
        rank(CATALOG, ["q"], {}, k=k)


def test_demo_sized_run_is_fast():
    rng = np.random.default_rng(0)
    catalog = [
        _row(f"{fam}-{n}{s}", fam, f"part {n} variant {s} {rng.choice(['pump', 'valve', 'relay'])}")
        for fam in (f"F{f:02d}" for f in range(60))
        for n, s in ((1, "A"), (1, "B"), (2, "A"), (2, "8"), (3, "S"))
    ]
    texts = [r["id"] for r in catalog] + [f"{r['family']} {r['description']}" for r in catalog]
    texts = texts * 2  # 1200 queries over 300 items
    vec = {"m": (rng.standard_normal((len(catalog), 64)), rng.standard_normal((len(texts), 64)))}
    start = time.perf_counter()
    out = rank(catalog, texts, vec)
    elapsed = time.perf_counter() - start
    assert len(out["exact"]) == len(texts)
    assert elapsed < 10, elapsed
