import json
from pathlib import Path

import pytest

from idneedle_bench import encode
from idneedle_bench.corpus import load

ROW = {"text": "ax", "kind": "identifier", "target": "AX-1", "variant": "exact", "confuser_type": "ocr"}


def files(tmp: Path, query: str = json.dumps(ROW)) -> tuple[Path, Path]:
    c, q = tmp / "catalog.csv", tmp / "queries.jsonl"
    c.write_text("id,family,description\nAX-1,AX,Dial\n")
    q.write_text(query)
    return c, q


@pytest.mark.parametrize(
    ("query", "error"),
    [
        ("[]", "JSON object"),
        ("{", "Expecting"),
        ("{}", "missing"),
        (json.dumps(ROW | {"target": "no"}), "unknown target"),
        (json.dumps(ROW | {"kind": "other"}), "kind"),
        ("", "nonempty"),
        (" \t\n", "nonempty"),
        (json.dumps(ROW | {"id_bucket": "typo"}), "id_bucket"),
        (json.dumps(ROW | {"qualifier_mode": "lexical"}), "qualifier_mode"),
    ],
)
def test_query_errors(tmp_path, query, error):
    with pytest.raises(ValueError, match=error):
        load(*files(tmp_path, query))


def test_whitespace_lines_preserve_line_diagnostics(tmp_path):
    c, q = files(tmp_path, "\n " + json.dumps(ROW) + "\n\t\n")
    assert load(c, q)[1] == [ROW]
    with q.open("a") as f:
        f.write("{oops")
    with pytest.raises(ValueError, match="queries.jsonl:4"):
        load(c, q)


def test_duplicate_id(tmp_path):
    c, q = files(tmp_path)
    with c.open("a") as f:
        f.write("AX-1,AX,Replacement\n")
    with pytest.raises(ValueError, match="duplicate id"):
        load(c, q)


@pytest.mark.parametrize("via_encoder", [False, True])
@pytest.mark.parametrize("problem", ["duplicate header", "extra cell", "duplicate target"])
def test_ambiguous_inputs_fail_before_scoring_or_encoding(tmp_path, monkeypatch, problem, via_encoder):
    c, q = files(tmp_path)
    if problem == "duplicate header":
        c.write_text("id,family,description,id\nWRONG,AX,Dial,AX-1\n")
    elif problem == "extra cell":
        c.write_text("id,family,description\nAX-1,AX,Dial,red\n")
    else:
        q.write_text('{"target":"WRONG",' + json.dumps(ROW)[1:])

    monkeypatch.setattr(encode, "encode", lambda *_: pytest.fail("inference attempted on ambiguous input"))
    with pytest.raises(ValueError, match=r"(catalog\.csv|queries\.jsonl):\d+: (duplicate|extra)"):
        if via_encoder:
            encode.regenerate(tmp_path, tmp_path)
        else:
            load(c, q)
