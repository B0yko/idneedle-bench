"""Tests of idneedle_bench.rank: every retriever, the shared contract, and the exact-column guards."""

from __future__ import annotations

import hashlib
import time

import numpy as np
import pytest

from idneedle_bench.rank import RRF_K, normalize_id, rank, retriever_names

EXACT = ("exact-tiered", "exact-normalised")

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
    assert list(out) == [
        "fts5",
        "fts5+normid",
        "bm25s",
        "ngram",
        "mini",
        "bge",
        "rrf-mini",
        "rrf-bge",
        "rrf-normid-mini",
        "rrf-normid-bge",
        "exact-tiered",
        "exact-normalised",
        "exact+rerank",
    ]
    assert list(out) == retriever_names(["mini", "bge"])
    assert "exact" not in out and "rrf" not in out  # the retired single-column names are gone, not aliased


def test_without_vectors_only_label_free_lexical_and_exact():
    out = rank(CATALOG, QUERIES, {})
    assert list(out) == ["fts5", "fts5+normid", "bm25s", "ngram", "exact-tiered", "exact-normalised"]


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
    for name in ("fts5", "fts5+normid", "bm25s", "ngram", "mini", "rrf-mini", "rrf-bge"):
        assert len(out[name][0]) == 10, name
    out = rank(catalog, texts, {}, k=25)
    assert len(out["fts5"][0]) == 25
    assert len(out["fts5+normid"][0]) == 25


def test_empty_and_symbol_only_queries_return_nothing_lexically():
    out = rank(CATALOG, ["", "!!! ---"], {})
    for name in ("fts5", "fts5+normid", "bm25s", "ngram", *EXACT):
        assert out[name] == [[], []], name


def test_fts5_casefolds_index_and_query_symmetrically():
    # unicode61 alone does not expand sharp s to ss, but the query tokenizer does.
    row = _row("Straße42", "S", "part")
    out = rank([row], ["Straße42", "STRASSE42"], {})
    for key in ("fts5", "fts5+normid", "bm25s"):
        assert out[key] == [[0], [0]]


def test_tokenless_catalog_does_not_abort_other_retrievers():
    out = rank([_row("+++", "S", "---")], ["+++", "absent"], {})
    for key in ("fts5", "fts5+normid", "bm25s"):
        assert out[key] == [[], []]
    assert out["ngram"] == [[0], []]


def test_lexical_retrievers_never_pad_with_zero_score_documents():
    out = rank(CATALOG, ["gland"], {})
    assert _ids(CATALOG, out["fts5"][0]) == ["ZX-9"]
    assert _ids(CATALOG, out["fts5+normid"][0]) == ["ZX-9"]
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
    for col in EXACT:
        assert _ids(catalog, out[col][1]) == expected, col
    assert expected != sorted(expected)  # the neutral key differs from the plain ID order here


# ---------------------------------------------------------------------------------------------------------------------
# Lexical retrievers


def test_fts5_and_bm25s_keep_single_character_tokens():
    out = rank(CATALOG, ["AX-104-8"], {})
    assert _ids(CATALOG, out["fts5"][0])[0] == "AX-104-8"
    assert _ids(CATALOG, out["fts5+normid"][0])[0] == "AX-104-8"
    assert _ids(CATALOG, out["bm25s"][0])[0] == "AX-104-8"


def test_fts5_query_syntax_cannot_break_out():
    out = rank(CATALOG, ['pump" OR NEAR(', "AND OR NOT", "col:pump"], {})
    for name in ("fts5", "fts5+normid"):
        assert out[name][0], name  # quoted terms: no syntax error, still a match on "pump"
        assert out[name][1] == [], name
        assert out[name][2], name


@pytest.mark.parametrize("query", ["ax1048", "AX 104 8", "AX\u2011104\u20118", "ax 1048 pump", "AX104-8"])
def test_fts5_normid_finds_ids_whatever_the_separators(query):
    out = rank(CATALOG, [query], {})
    assert _ids(CATALOG, out["fts5+normid"][0])[0] == "AX-104-8"


def test_fts5_normid_adds_only_the_normalised_id_column():
    # joined runs search the normid column only: "24 V" never becomes a description word "24v",
    # and family stems (RT-815, AX-104) are not indexed, so they add nothing
    catalog = [_row("PS-1", "PS", "power supply 24v"), _row("PS-2", "PS", "power supply 12v"), *CATALOG]
    texts = ["supply 24 V", "RT-815 relay", "AX 104", "nothing like this", "ax1048"]
    out = rank(catalog, texts, {})
    assert out["fts5+normid"][:4] == out["fts5"][:4]
    assert out["fts5"][4] == [] and out["fts5+normid"][4]  # vanilla fts5 is kept as it was


def test_fts5_normid_joins_only_adjacent_tokens_in_order():
    catalog = [_row("AB-12", "AB", "part"), _row("12-AB", "12", "part"), _row("ZZ-9", "ZZ", "part")]
    out = rank(catalog, ["12 AB", "AB x 12"], {})
    assert _ids(catalog, out["fts5+normid"][0])[0] == "12-AB"  # "12ab" joined in query order
    # "AB x 12" never joins AB and 12 across x: both IDs tie on the shared tokens
    assert sorted(_ids(catalog, out["fts5+normid"][1])) == ["12-AB", "AB-12"]
    assert out["fts5+normid"][1] == out["fts5"][1]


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


def test_model_order_affects_only_the_primary_rerank():
    texts = ["AX-104 for 24 V", "stainless pump", "KV 220 EU"]
    vec = _vectors(CATALOG, texts)
    swapped = {"bge": vec["bge"], "mini": vec["mini"]}
    a = rank(CATALOG, texts, vec)
    b = rank(CATALOG, texts, swapped)
    assert a["mini"] == b["mini"] and a["bge"] == b["bge"]
    only_mini = rank(CATALOG, texts, {"mini": vec["mini"]})
    only_bge = rank(CATALOG, texts, {"bge": vec["bge"]})
    for prefix in ("rrf-", "rrf-normid-"):
        mini, bge = prefix + "mini", prefix + "bge"
        assert a[mini] == b[mini] == only_mini[mini]
        assert a[bge] == b[bge] == only_bge[bge]
        assert bge not in only_mini and mini not in only_bge
    # the rerank uses the first key only
    assert a["exact+rerank"] == only_mini["exact+rerank"]
    assert b["exact+rerank"] == only_bge["exact+rerank"]


def test_rrf_per_model_fuses_fts5_with_that_model():
    catalog = [_row("D0", "D0", "alpha"), _row("D1", "D1", "beta"), _row("D2", "D2", "gamma"), _row("D3", "D3", "x")]
    docs_a = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5], [-1.0, 0.0]], dtype=np.float32)
    docs_b = docs_a[:, ::-1].copy()  # the second model prefers the other axis
    queries = np.array([[1.0, 0.0]], dtype=np.float32)
    out = rank(catalog, ["gamma"], {"a": (docs_a, queries), "b": (docs_b, queries)})
    # FTS5 puts D2 first in both fusions; the dense half differs: D0 for "a", D1 for "b"
    assert _ids(catalog, out["rrf-a"][0])[:2] == ["D2", "D0"]
    assert _ids(catalog, out["rrf-b"][0])[:2] == ["D2", "D1"]


def test_normid_fusion_recovers_compact_id_with_dense_credit_below_k():
    # Plain FTS5 misses the compact ID. The normalised field finds row 0, which both models rank second.
    # It wins the new fusion only if the dense list goes deeper than the one result requested.
    queries = np.array([[1.0, 0.0]])
    docs_a = np.array([[0.6, 0.8], [1.0, 0.0], [0.0, 1.0]])
    docs_b = docs_a[[0, 2, 1]]
    out = rank(CATALOG[:3], ["ax1048"], {"a": (docs_a, queries), "b": (docs_b, queries)}, k=1)
    assert out["fts5"] == [[]] and out["fts5+normid"] == [[0]]
    assert out["rrf-a"] == [[1]] and out["rrf-b"] == [[2]]
    assert out["rrf-normid-a"] == out["rrf-normid-b"] == [[0]]


def test_fusions_use_lexical_credit_below_k():
    # Row 0 has the lower BM25 score, but is the only lexical match near the top of the dense list.
    catalog = [_row(str(i), str(i), text) for i, text in enumerate(["alpha beta", "alpha", "x", "y", "z"])]
    docs = np.array([[1, 0], [-1, 0], [0, 1], [0, 1], [0, 1]])
    out = rank(catalog, ["alpha"], {"toy": (docs, np.array([[1, 0]]))}, k=1)
    assert out["fts5"] == out["fts5+normid"] == [[1]]
    assert out["rrf-toy"] == out["rrf-normid-toy"] == [[0]]


def test_rrf_equal_weights_by_hand():
    fillers = [(f"F{n}", f"filler {n}") for n in range(4)]  # keeps the IDF of "alpha" above FTS5's clamp
    pairs = [("D0", "alpha beta"), ("D1", "alpha"), ("D2", "gamma"), *fillers]
    catalog = [_row(n, n, d) for n, d in pairs]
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
    assert _ids(catalog, out["rrf-toy"][0])[:3] == sorted(fused, key=lambda d: -fused[d]) == ["D1", "D0", "D2"]


def test_fts5_keeps_matches_of_very_common_terms():
    # "pump" is in 3 of 4 documents: FTS5 clamps its IDF to 1e-6, the matches must still come back
    catalog = [_row(f"P-{n}", "P", "pump") for n in range(3)] + [_row("V-1", "V", "valve")]
    out = rank(catalog, ["pump"], {})
    assert sorted(_ids(catalog, out["fts5"][0])) == ["P-0", "P-1", "P-2"]


def test_rrf_gives_tied_component_scores_the_same_rank():
    catalog = [_row(n, n, "same text") for n in ("T1", "T2")]
    docs = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    queries = np.array([[1.0, 0.0]], dtype=np.float32)
    out = rank(catalog, ["same"], {"toy": (docs, queries)})
    # both tie in both lists, so both fused scores are equal and the neutral key decides
    expected = sorted(["T1", "T2"], key=lambda s: hashlib.sha256(s.encode()).digest())
    assert _ids(catalog, out["rrf-toy"][0]) == expected


# ---------------------------------------------------------------------------------------------------------------------
# Exact columns: spans and guards shared by both


def test_normalize_id():
    assert normalize_id("ax 104-8") == normalize_id("AX-104-8") == normalize_id("AX1048") == "ax1048"
    assert normalize_id("RT-0815") != normalize_id("RT-815")  # leading zeros are kept
    assert normalize_id("AX-1O4") != normalize_id("AX-104")  # OCR look-alikes are kept
    assert normalize_id("AX\u2011104\u20118") == "ax1048"  # non-breaking hyphens separate like any other symbol


@pytest.mark.parametrize("col", EXACT)
@pytest.mark.parametrize(
    "query", ["AX-104-8", "ax1048", "AX 104 8 pump", "ax-104 8", "where is AX104-8?", "AX\u2011104\u20118"]
)
def test_exact_full_id_variants(query, col):
    out = rank(CATALOG, [query], {})
    assert _ids(CATALOG, out[col][0]) == ["AX-104-8"]


@pytest.mark.parametrize("col", EXACT)
def test_exact_family_when_no_full_id(col):
    out = rank(CATALOG, ["AX-104 for 24 V"], {})
    assert sorted(_ids(CATALOG, out[col][0])) == ["AX-104-8", "AX-104-B", "AX-104-S"]


@pytest.mark.parametrize("col", EXACT)
def test_exact_abstains_without_id_or_family(col):
    out = rank(CATALOG, ["AX-1O4-8", "solenoid valve with EU plug", "AX1O4"], {})
    assert out[col] == [[], [], []]


@pytest.mark.parametrize("col", EXACT)
@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("XAX-104-8", []),  # ID and family inside a longer token on the left: no match at all
        ("AX1048X", []),  # ID inside a longer token on the right
        ("AX1045 9", ["AX-1045"]),  # "AX10459" is no key; AX-1045 alone is
        ("AX-104-89", ["AX-104-8", "AX-104-B", "AX-104-S"]),  # not the ID AX-104-8: only the family stem matches
    ],
)
def test_exact_does_not_match_ids_inside_other_tokens(query, expected, col):
    out = rank(CATALOG, [query], {})
    assert sorted(_ids(CATALOG, out[col][0])) == expected


@pytest.mark.parametrize("col", EXACT)
def test_exact_family_stem_does_not_match_inside_another_id(col):
    catalog = [_row("AX-10-1", "AX-10", "small pump"), _row("AX-104-8", "AX-104", "big pump")]
    out = rank(catalog, ["AX-104-8", "AX-104 big", "AX1048", "AX-10 small"], {})
    assert [_ids(catalog, r) for r in out[col]] == [["AX-104-8"], ["AX-104-8"], ["AX-104-8"], ["AX-10-1"]]


@pytest.mark.parametrize("col", EXACT)
def test_exact_ax1045_is_not_family_ax104(col):
    out = rank(CATALOG, ["AX-1045 manual"], {})
    assert _ids(CATALOG, out[col][0]) == ["AX-1045"]


@pytest.mark.parametrize("col", EXACT)
def test_exact_longest_match_wins(col):
    out = rank(CATALOG, ["KV-220-EU", "KV 220 EU", "KV-220 spare"], {})
    assert _ids(CATALOG, out[col][0]) == ["KV-220-EU"]
    assert _ids(CATALOG, out[col][1]) == ["KV-220-EU"]
    # KV-220 is an ID and also the family stem of KV-220-EU: the ID comes first, its family variant after it
    assert _ids(CATALOG, out[col][2]) == ["KV-220", "KV-220-EU"]


@pytest.mark.parametrize("col", EXACT)
def test_exact_longer_family_beats_shorter_id(col):
    catalog = [
        _row("AX-104", "AX-104", "base pump"),
        _row("AX-104-S-1", "AX-104-S", "stainless pump one"),
        _row("AX-104-S-2", "AX-104-S", "stainless pump two"),
    ]
    out = rank(catalog, ["AX-104-S for 24 V", "AX-104 for 24 V"], {})
    assert sorted(_ids(catalog, out[col][0])) == ["AX-104-S-1", "AX-104-S-2"]
    assert _ids(catalog, out[col][1]) == ["AX-104"]


@pytest.mark.parametrize("col", EXACT)
def test_exact_family_with_leading_zero_differs_from_id(col):
    # RT-0815 is the ID, its family stem is RT-815: each is found by its own literal form
    out = rank(CATALOG, ["RT-0815", "RT-815 relay"], {})
    assert _ids(CATALOG, out[col][0]) == ["RT-0815"]
    assert _ids(CATALOG, out[col][1]) == ["RT-0815"]


@pytest.mark.parametrize("col", EXACT)
def test_exact_several_ids_in_one_query(col):
    out = rank(CATALOG, ["replace AX-104-8 with AX-104-S"], {})
    assert sorted(_ids(CATALOG, out[col][0])) == ["AX-104-8", "AX-104-S"]


@pytest.mark.parametrize("col", EXACT)
def test_exact_separator_only_ids_never_match(col):
    # an ID with no letters or digits has no key; its literal must not match separators in a query
    catalog = [_row("-/-", "-/-", "spacer"), _row("AX-1", "AX", "pump")]
    out = rank(catalog, ["-/-", "AX -/- 1", "spacer -/-"], {})
    assert out[col][0] == [] and out[col][2] == []
    assert _ids(catalog, out[col][1]) == ["AX-1"]  # the separators between AX and 1 are only separators


# ---------------------------------------------------------------------------------------------------------------------
# exact-tiered versus exact-normalised: separator siblings

SEP = [
    _row("AX-104-X1", "AX-104", "pump one"),
    _row("AX-104 X1", "AX-104", "pump two"),
    _row("AX-104-X-1", "AX-104", "pump three"),
    _row("AX-104-X1-B", "AX-104", "pump four"),
]
SEP_KEY = [r["id"] for r in SEP if normalize_id(r["id"]) == "ax104x1"]


def _hash_order(ids: list[str]) -> list[str]:
    return sorted(ids, key=lambda s: hashlib.sha256(s.encode()).digest())


@pytest.mark.parametrize("literal", ["AX-104-X1", "AX-104 X1", "AX-104-X-1", "ax-104 x1", "need AX-104 X1 today"])
def test_tiered_puts_the_literal_id_first(literal):
    out = rank(SEP, [literal], {})
    target = next(r["id"] for r in SEP if r["id"].casefold() in literal.casefold())
    ranked = _ids(SEP, out["exact-tiered"][0])
    assert ranked[0] == target
    assert sorted(ranked) == sorted(SEP_KEY)  # the other separator siblings follow; nothing else is added
    assert ranked[1:] == _hash_order([i for i in SEP_KEY if i != target])


@pytest.mark.parametrize("query", ["AX-104-X1", "AX-104 X1", "AX-104-X-1"])
def test_normalised_ignores_the_literal_form(query):
    out = rank(SEP, [query], {})
    assert _ids(SEP, out["exact-normalised"][0]) == _hash_order(SEP_KEY)


@pytest.mark.parametrize("query", ["AX104X1", "ax 104 x 1", "AX\u2011104\u2011X1", "AX-104--X1", "AX-104_X1"])
def test_tiered_without_a_literal_match_falls_back_to_the_normalised_order(query):
    # no catalog ID is literally in the query (a non-breaking hyphen is not the ASCII hyphen of the ID)
    out = rank(SEP, [query], {})
    assert _ids(SEP, out["exact-tiered"][0]) == _ids(SEP, out["exact-normalised"][0]) == _hash_order(SEP_KEY)


@pytest.mark.parametrize(("query", "expected"), [("rx", "RX"), ("need RX# please", "RX#"), ("find (rx)", "(RX)")])
def test_literal_tier_preserves_edge_punctuation(query, expected):
    rows = [_row(x, "RX", "part") for x in ("RX", "RX#", "(RX)")]
    result = rank(rows, [query], {})
    assert rows[result["exact-tiered"][0][0]]["id"] == expected


def test_tiered_literal_never_matches_part_of_a_longer_id():
    out = rank(SEP, ["AX-104 X1-B", "AX-104-X1-B", "AX-104 X1B"], {})
    for col in EXACT:
        assert _ids(SEP, out[col][0]) == ["AX-104-X1-B"], col  # "AX-104 X1" is a literal prefix, not the ID
        assert _ids(SEP, out[col][1]) == ["AX-104-X1-B"], col
        # "x1b" is one token, so neither ax104x1 nor ax104x1b is token-aligned except the full key
        assert _ids(SEP, out[col][2]) == ["AX-104-X1-B"], col


def test_exact_ambiguous_normalised_ids_in_both_columns():
    catalog = [
        _row("AX-1048", "AX", "pump one"),
        _row("AX-104-8", "AX-104", "pump two"),
        _row("AX 104 8", "AX-104", "pump three"),
    ]
    neutral = _hash_order([r["id"] for r in catalog])
    for rows in (catalog, catalog[::-1]):
        out = rank(rows, ["AX-104-8", "ax1048"], {})
        assert _ids(rows, out["exact-normalised"][0]) == neutral
        assert _ids(rows, out["exact-tiered"][0]) == ["AX-104-8", *(i for i in neutral if i != "AX-104-8")]
        assert _ids(rows, out["exact-tiered"][1]) == neutral  # no literal hit: same as the normalised column


# ---------------------------------------------------------------------------------------------------------------------
# Base item listed next to its variants (an ID that is also a family stem)

BEARINGS = [
    _row("6205", "6205", "deep groove ball bearing open"),
    _row("6205-2RS", "6205", "deep groove ball bearing rubber seals"),
    _row("6205-2Z", "6205", "deep groove ball bearing metal shields"),
    _row("6206-2RS", "6206", "deep groove ball bearing rubber seals 30 mm"),
]
FAMILY_6205 = ["6205", "6205-2RS", "6205-2Z"]


def _bearing_vectors(texts: list[str], prefer: list[str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """One-hot dense model: every query points at the catalog row named in ``prefer`` (same position)."""
    docs = np.eye(len(BEARINGS), dtype=np.float32)
    queries = np.stack([docs[[r["id"] for r in BEARINGS].index(p)] for p in prefer])
    assert len(queries) == len(texts)
    return {"toy": (docs, queries)}


@pytest.mark.parametrize("query", ["6205", "6205 ", "(6205)", "6205?"])
def test_bare_base_id_ranks_the_base_first_in_every_exact_column(query):
    # the dense model prefers a variant: a query that is only the base ID still gets the base item first
    out = rank(BEARINGS, [query], _bearing_vectors([query], ["6205-2Z"]))
    for col in (*EXACT, "exact+rerank"):
        ranked = _ids(BEARINGS, out[col][0])
        assert ranked[0] == "6205", col
        assert sorted(ranked) == sorted(FAMILY_6205), col  # the family follows; never 6206-2RS
    assert _ids(BEARINGS, out["exact+rerank"][0]) == ["6205", "6205-2Z", "6205-2RS"]  # variants by dense
    assert _ids(BEARINGS, out["exact-tiered"][0])[1:] == _hash_order(["6205-2RS", "6205-2Z"])


@pytest.mark.parametrize(
    ("query", "target"),
    [
        ("6205 bearing with metal shields", "6205-2Z"),
        ("6205 with rubber seals", "6205-2RS"),
        ("open 6205 bearing", "6205"),
    ],
)
def test_base_id_with_an_attribute_lets_the_rerank_pick_the_variant(query, target):
    out = rank(BEARINGS, [query], _bearing_vectors([query], [target]))
    reranked = _ids(BEARINGS, out["exact+rerank"][0])
    assert reranked[0] == target
    assert sorted(reranked) == sorted(FAMILY_6205)
    for col in EXACT:  # the lookup alone cannot read the attribute: the named ID first, its family after
        assert _ids(BEARINGS, out[col][0])[0] == "6205", col
        assert sorted(_ids(BEARINGS, out[col][0])) == sorted(FAMILY_6205), col


@pytest.mark.parametrize("query", ["6205-2Z", "6205 2Z", "62052Z", "6205\u20112Z", "6205-2Z metal shields"])
def test_full_variant_id_is_only_that_variant(query):
    out = rank(BEARINGS, [query], _bearing_vectors([query], ["6205"]))
    for col in (*EXACT, "exact+rerank"):
        assert _ids(BEARINGS, out[col][0]) == ["6205-2Z"], col


def test_base_and_family_union_has_no_duplicates_and_ignores_other_families():
    out = rank(BEARINGS, ["6205 and 6205", "6205 6206-2RS"], {})
    for col in EXACT:
        first, second = out[col]
        assert len(first) == len(set(first)) == 3, col
        assert sorted(_ids(BEARINGS, second)) == [*FAMILY_6205, "6206-2RS"], col


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_bearing_rankings_do_not_depend_on_row_order(seed):
    texts = ["6205", "6205 bearing with metal shields", "6205-2Z", "6205 rubber seals", "6206"]
    vec = _bearing_vectors(texts, ["6205-2Z", "6205-2Z", "6205", "6205-2RS", "6205"])
    perm = np.random.default_rng(seed).permutation(len(BEARINGS))
    shuffled = [BEARINGS[i] for i in perm]
    a = rank(BEARINGS, texts, vec)
    b = rank(shuffled, texts, {"toy": (vec["toy"][0][perm], vec["toy"][1])})
    for name in a:
        assert [_ids(BEARINGS, r) for r in a[name]] == [_ids(shuffled, r) for r in b[name]], name


# ---------------------------------------------------------------------------------------------------------------------
# Exact column with dense rerank


def test_rerank_orders_family_by_primary_dense_scores():
    catalog = CATALOG[:3]
    docs = np.array([[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]], dtype=np.float32)
    queries = np.array([[0.0, 1.0]], dtype=np.float32)
    out = rank(catalog, ["AX-104 at 12 V"], {"toy": (docs, queries)})
    assert _ids(catalog, out["exact+rerank"][0]) == ["AX-104-B", "AX-104-S", "AX-104-8"]


def test_rerank_breaks_ambiguous_normalised_ids_by_dense_when_no_literal_matches():
    catalog = [_row("AX-1048", "AX", "pump one"), _row("AX-104-8", "AX-104", "pump two"), _row("ZZ-1", "ZZ", "x")]
    docs = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    queries = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
    out = rank(catalog, ["ax 1048", "AX 104 8"], {"toy": (docs, queries)})
    assert _ids(catalog, out["exact+rerank"][0]) == ["AX-104-8", "AX-1048"]  # ZZ-1 is not a candidate
    assert _ids(catalog, out["exact+rerank"][1]) == ["AX-1048", "AX-104-8"]


def test_rerank_keeps_the_literal_tier_above_dense():
    catalog = [_row("AX-1048", "AX", "pump one"), _row("AX-104-8", "AX-104", "pump two")]
    docs = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    queries = np.array([[0.0, 1.0], [0.0, 1.0]], dtype=np.float32)  # dense prefers AX-104-8 both times
    out = rank(catalog, ["AX-1048", "AX-1048 pump two"], {"toy": (docs, queries)})
    assert _ids(catalog, out["exact+rerank"][0]) == ["AX-1048", "AX-104-8"]
    assert _ids(catalog, out["exact+rerank"][1]) == ["AX-1048", "AX-104-8"]


def test_rerank_falls_back_to_dense_without_id_or_family():
    texts = ["AX-1O4-8", "solenoid valve with EU plug", "", "AX-104-8"]
    out = rank(CATALOG, texts, _vectors(CATALOG, texts))
    for col in EXACT:
        assert out[col][:3] == [[], [], []], col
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
        ([_row("A-1", " ", "x")], {}, "blank family"),
        ([_row("A-1", "", "x")], {}, "blank family"),
        *(
            ([_row("A-1", "A", "x")], {key: (np.ones((1, 2)), np.ones((1, 2)))}, "collides")
            for key in ("exact", "rrf", "exact-tiered", "exact-normalised", "exact+rerank", "fts5+normid", "rrf-m")
        ),
        ([_row("A-1", "A", "x")], {"": (np.ones((1, 2)), np.ones((1, 2)))}, "nonempty string"),
        ([_row("A-1", "A", "x")], {"m": (np.ones((2, 2)), np.ones((1, 2)))}, "do not match"),
        ([_row("A-1", "A", "x")], {"m": (np.ones((1, 2)), np.ones((1, 3)))}, "dimensions"),
        ([_row("A-1", "A", "x")], {"m": (np.full((1, 2), np.nan), np.ones((1, 2)))}, "non-finite"),
        ([_row("A-1", "A", "x")], {"m": np.ones((1, 2))}, "tuple"),
    ],
)
def test_validation_errors(catalog, vectors, message):
    with pytest.raises(ValueError, match=message):
        rank(catalog, ["q"], vectors)


@pytest.mark.parametrize("keys", [["normid-m"], ["m", "normid-m"], ["rrf-normid-m", "m"]])
def test_ambiguous_fusion_names_are_rejected(keys):
    pair = (np.ones((len(CATALOG), 1)), np.ones((1, 1)))
    with pytest.raises(ValueError, match="collides"):
        rank(CATALOG, ["q"], dict.fromkeys(keys, pair))
    with pytest.raises(ValueError, match="collides"):
        retriever_names(keys)


def test_retriever_names_rejects_duplicate_dense_keys():
    with pytest.raises(ValueError, match="duplicate"):
        retriever_names(["m", "m"])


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
    assert all(len(out[col]) == len(texts) for col in EXACT)
    assert elapsed < 10, elapsed
