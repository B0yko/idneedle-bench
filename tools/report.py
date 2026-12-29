"""Regenerate all reported values from the bundled rankings (never from stored metrics)."""

import argparse
import io
import json
import re
import tomllib
from datetime import date
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from idneedle_bench.bench import TITLES, bundled, cached, demo_text
from idneedle_bench.corpus import DATA, load
from idneedle_bench.encode import _SPECS, MODELS
from idneedle_bench.metrics import BOOT_REPS, METRICS, REFERENCE, bootstrap_settings, measure
from idneedle_bench.rank import rank

ROOT = Path(__file__).resolve().parents[1]
DATE = "2026-12-06"


def pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def pair_cosines(vectors: np.ndarray, families: list[str]) -> dict:
    """Cosine for each unordered pair of distinct catalog records, weighted once per pair."""
    unit = vectors.astype(np.float64)
    unit /= np.linalg.norm(unit, axis=1, keepdims=True)
    i, j = np.triu_indices(len(unit), k=1)
    values = np.clip(np.einsum("ij,ij->i", unit[i], unit[j]), -1, 1)
    same = np.asarray(families)[i] == np.asarray(families)[j]
    result = {}
    for key, vals in [("siblings", values[same]), ("other_families", values[~same])]:
        result[key] = {
            "pairs": len(vals),
            "min": round(float(vals.min()), 6) if len(vals) else None,
            "mean": round(float(vals.mean()), 6) if len(vals) else None,
            "max": round(float(vals.max()), 6) if len(vals) else None,
        }
    return result


def model_summary() -> str:
    """Checkpoint counts and weight upload years, not graph sizes or Hub creation dates."""
    metadata = json.loads((ROOT / "docs/model-metadata.json").read_text(encoding="utf-8"))
    models = []
    for key in MODELS:
        spec = _SPECS[key]
        source = metadata[key]
        if (source["id"], source["sha"]) != (spec.repo, spec.revision):
            raise ValueError(f"{key}: checkpoint metadata does not match the pinned encoder revision")
        year = date.fromisoformat(source["weights_date"]).year
        models.append(f"`{spec.repo}` ({source['safetensors_f32'] / 1e6:.1f}M parameters, {year})")
    return " and ".join(models)


def finding(data: dict) -> str:
    classes = data["seeded"]["classes"]
    ids = classes["id_recoverable"]
    means = [g["siblings"]["mean"] for ds in data.values() for g in ds["document_pair_cosines"].values()]
    others = [g["other_families"]["mean"] for ds in data.values() for g in ds["document_pair_cosines"].values()]
    lines = []
    example = data["seeded"]["examples"].get("identifier")
    if example:
        lines += [
            f"For `{example['query']}`, MiniLM returned `{example['first']['minilm']}`. "
            f"Literal-first lookup returned the requested SKU, `{example['target']}`.",
            "",
        ]
    lines += [
        "**Wrong-sibling rate** is the share of queries where the first result is a different item in the requested family. "
        "Results from other families and searches that return nothing count as neither swaps nor hits.",
        "",
        f"First results for {ids['queries']} generated ID queries across {ids['target_families']} target families in the seeded catalog. "
        "This [recoverable subset](docs/method.md#which-queries-are-in-the-headline) excludes OCR collisions and "
        "separator-only families. Different spellings of the same ID count separately. "
        "Brackets show 95% intervals from [resampling whole families](docs/method.md).",
        "",
        "| Lookup | Wrong sibling | Requested item |",
        "|---|---:|---:|",
    ]

    def estimate(metric: dict) -> str:
        lo, hi = metric["ci95"]
        return f"{pct(metric['rate'])} ({metric['count']}/{ids['queries']}) [{pct(lo)}, {pct(hi)}]"

    for label, key in [
        ("MiniLM", "minilm"),
        ("BGE", "bge"),
        ("Normalized-ID BM25", "fts5+normid"),
        ("Normalized-ID BM25 + MiniLM", "rrf-normid-minilm"),
        ("Normalized-ID BM25 + BGE", "rrf-normid-bge"),
        ("Literal ID, then normalized ID", REFERENCE),
    ]:
        row = ids["methods"][key]
        lines.append(f"| {label} | {estimate(row['wrong@1'])} | {estimate(row['hit@1'])} |")

    sensitivity = data["seeded"]["lexical_tie_wrong"]

    def hits(group: str, method: str) -> str:
        cohort = classes[group]
        return f"{cohort['methods'][method]['hit@1']['count']}/{cohort['queries']}"

    lines += [
        "",
        "The hybrids combine BM25 and vector rankings with equal-weight reciprocal rank fusion. "
        "Tied scores use a fixed hash of the ID. Changing only that tie-break to prefer the higher BM25 rank "
        f"gives wrong-sibling rates of {pct(sensitivity['minilm'])} (MiniLM) and {pct(sensitivity['bge'])} (BGE) "
        "on the same queries. [Tie policy](docs/retrievers.md#fusion-ties).",
        "",
        f"The small encoders run locally on CPU: {model_summary()}. [Model sources](docs/models.md#model-recipes).",
        "",
        "Each catalog vector combines an ID with its description. Across both encoders and catalogs, "
        f"mean cosine similarity ranged from {min(means):.3f} to {max(means):.3f} for sibling records "
        f"and from {min(others):.3f} to {max(others):.3f} across families. These are "
        "[catalog averages](docs/method.md#why-compare-the-vectors), not an explanation for any particular miss.",
        "",
        "ID-only lookup ignores attributes. On seeded paraphrases, reranking within the matched "
        f"family put the target first on {hits('qualifier_paraphrase', 'exact+rerank')} queries, "
        f"versus {hits('qualifier_paraphrase', REFERENCE)} for lookup alone and {hits('qualifier_paraphrase', 'ngram')} "
        f"for character n-grams. On seeded description-only queries, BGE hit {hits('description', 'bge')}. "
        "[Every method, both catalogs](#demo).",
    ]
    return "\n".join(lines)


def card(data: dict) -> str:
    lines = [
        f"# Wrong-sibling rate | {DATE}",
        "",
        "Reproduce: `make report`. Rates are percentages of all queries in each class, including abstentions.",
        "The last column compares wrong@1 to literal-first exact lookup (`exact-tiered`) in percentage points (paired family-bootstrap 95% interval).",
    ]
    for key, res in data.items():
        lines += ["", f"## {TITLES[key]}"]
        lines += [
            "",
            "Cosine similarity of catalog records (all distinct unordered pairs, no query vectors):",
            "",
            "| Encoder | Sibling pairs | Min | Mean | Max | Other-family pairs | Other-family mean |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for model, geometry in res["document_pair_cosines"].items():
            sib, other = geometry["siblings"], geometry["other_families"]
            lines.append(
                f"| {model} | {sib['pairs']} | {sib['min']:.3f} | {sib['mean']:.3f} | {sib['max']:.3f} | {other['pairs']} | {other['mean']:.3f} |"
            )
        dropped = res["variants"]["id_recoverable"]["separators_dropped"]
        sep_hits = ", ".join(
            f"{m} {dropped['methods'][m]['hit@1']}/{dropped['queries']}"
            for m in [REFERENCE, "fts5", "fts5+normid", "ngram"]
        )
        lines += ["", f"Recoverable IDs after dropping separators, hits at rank one: {sep_hits}."]
        variants = res["variants"]["id_separator_family"]
        for variant, label in [
            ("literal", "Literal spelling preserved"),
            ("separator_collision", "Spelling collapsed"),
        ]:
            v = variants[variant]
            exact = v["methods"]["exact-tiered"]["hit@1"]
            norm = v["methods"]["exact-normalised"]["hit@1"]
            lines += [
                "",
                f"{label}, separator-only families: literal-first lookup hit {exact}/{v['queries']} targets first; normalized-only lookup hit {norm}/{v['queries']}.",
            ]
        order = (
            "id_recoverable",
            "id_ocr_collision",
            "id_separator_family",
            "qualifier_lexical",
            "qualifier_paraphrase",
            "description",
            "identifier",
            "qualifier",
        )
        for kind in order:
            group = res["classes"][kind]
            lines += [
                "",
                f"### {kind} ({group['queries']} queries)",
                "",
                "| retriever | " + " | ".join(METRICS) + " | Δ wrong@1 [95% CI] |",
                "|---|" + "---:|" * (len(METRICS) + 1),
            ]
            for method, row in group["methods"].items():
                delta = row["wrong@1"]
                lo, hi = delta["delta_ci95"]
                lines.append(
                    "| "
                    + method
                    + " | "
                    + " | ".join(pct(row[m]["rate"]) for m in METRICS)
                    + f" | {delta['delta_vs_exact'] * 100:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] |"
                )
        by_rule = res["confusion"]["identifier"]
        methods = list(next(iter(by_rule.values()))["methods"])
        lines += [
            "",
            "### Identifier swaps by confuser type",
            "",
            "Counts of wrong siblings first, not all errors.",
            "",
            "| family rule | queries | " + " | ".join(methods) + " |",
            "|---|" + "---:|" * (len(methods) + 1),
        ]
        for rule, val in by_rule.items():
            lines.append(
                f"| {rule} | {val['queries']} | "
                + " | ".join(str(val["methods"][m]["wrong@1"]) for m in methods)
                + " |"
            )
    return "\n".join(lines) + "\n"


def figure(data: dict, dark: bool) -> bytes:
    bg, fg, line, dot = (
        ("#181818", "#fafafa", "#585858", "#eac18a") if dark else ("#ffffff", "#191919", "#d0d0d0", "#8c470f")
    )
    methods = list(data["seeded"]["classes"]["id_recoverable"]["methods"])
    hit_color = "#89d4c7" if dark else "#17675c"
    width, height = 1010, 130 + 38 * len(methods)
    im = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(im)
    title, body = ImageFont.load_default(size=24), ImageFont.load_default(size=18)
    draw.text((22, 16), "Which item came first?", fill=fg, font=title)
    draw.text(
        (22, 50),
        "Recoverable IDs   /   Circle: wrong sibling   /   Square: correct item   /   Scale: 0 to 100%",
        fill=fg,
        font=body,
    )
    for j, (name, res) in enumerate(data.items()):
        x = 185 + j * 412
        draw.text((x, 85), "Seeded catalog" if name == "seeded" else "ESCI titles + confusers", fill=fg, font=body)
        for i, method in enumerate(methods):
            y = 127 + i * 38
            if not j:
                draw.text((22, y - 11), method, fill=fg, font=body)
            row = res["classes"]["id_recoverable"]["methods"][method]
            for k, (metric, color) in enumerate([("wrong@1", dot), ("hit@1", hit_color)]):
                v = row[metric]["rate"]
                track_y = y - 4 + 8 * k
                draw.line((x, track_y, x + 218, track_y), fill=line, width=1)
                at = round(x + 218 * v)
                box = (at - 4, track_y - 4, at + 4, track_y + 4)
                (draw.rectangle if k else draw.ellipse)(box, fill=color)
                draw.text((x + 234 + 76 * k, y - 11), pct(v), fill=color, font=body)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def insert(section: str, value: str, text: str) -> str:
    start, end = f"<!-- {section}:start -->", f"<!-- {section}:end -->"
    if text.count(start) != 1 or text.count(end) != 1 or text.index(start) >= text.index(end):
        raise SystemExit(f"README.md: expected one ordered pair of markers for {section}")
    left, tail = text.split(start)
    _, right = tail.split(end)
    return f"{left}{start}\n{value}\n{end}{right}"


def render_readme(text: str, data: dict) -> str:
    python = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["requires-python"]
    size = sum(_SPECS[key].graph.size + _SPECS[key].tokenizer.size for key in MODELS)
    blocks = {
        "finding": finding(data),
        "demo": "```text\n" + demo_text(data) + "\n```",
        "install": f"Use [uv](https://docs.astral.sh/uv/) and Python `{python}` with SQLite FTS5. "
        "After installation, the demo and tests need neither a network connection nor model weights.",
        "download": f"The first custom run downloads about {size / 1e6:.0f} MB ({size / 2**20:.0f} MiB) "
        "of pinned model files, then encodes the text locally. The demo skips this download.",
    }
    prose = text
    for name, value in blocks.items():
        text = insert(name, value, text)
        prose = insert(name, "", prose)
    # Link destinations, ISO citation dates, license names and metric IDs (hit@1) aren't scores.
    for line in prose.splitlines():
        visible = re.sub(r"\]\([^)]+\)|\b\d{4}-\d{2}-\d{2}\b|Apache-2\.0", "", line)
        if re.search(r"(?<![A-Za-z0-9@])\d", visible):
            raise SystemExit(f"README.md: number outside generated blocks: {line}")
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail on stale results instead of writing")
    args = parser.parse_args()
    data = bundled(BOOT_REPS)
    for dataset, res in data.items():
        folder = DATA / dataset
        rows, queries = load(folder / "catalog.csv", folder / "queries.jsonl")
        docs = [r["id"] + " " + r["description"] for r in rows]
        texts = [q["text"] for q in queries]
        vecs = cached(folder / "vectors.npz", docs, texts)
        alternate = rank(rows, texts, vecs, lexical_ties=True)
        methods = measure(rows, queries, alternate)["classes"]["id_recoverable"]["methods"]
        res["lexical_tie_wrong"] = {m: methods[f"rrf-normid-{m}"]["wrong@1"]["rate"] for m in MODELS}
        with np.load(folder / "vectors.npz", allow_pickle=False) as archive:
            res["document_pair_cosines"] = {
                m: pair_cosines(archive[f"{m}_docs"], [r["family"] for r in rows]) for m in MODELS
            }
    readme = ROOT / "README.md"
    md = render_readme(readme.read_text(encoding="utf-8"), data)
    results = {
        "schema_version": 2,
        "experiment_date": DATE,
        "bootstrap": bootstrap_settings(),
        "datasets": data,
    }
    dest = ROOT / "results"
    files = {
        readme: md.encode(),
        dest / "card.md": card(data).encode(),
        dest / "results.json": (json.dumps(results, indent=2, allow_nan=False) + "\n").encode(),
    }
    for theme in ("light", "dark"):
        files[dest / f"wrong-sibling-{theme}.png"] = figure(data, theme == "dark")
    stale = []
    for path, content in files.items():
        if args.check:
            if path.suffix == ".png" and path.exists():
                # Zlib encoders can differ across platforms; compare decoded pixels.
                with Image.open(path) as a, Image.open(io.BytesIO(content)) as b:
                    if (a.size, a.mode, a.tobytes()) == (b.size, b.mode, b.tobytes()):
                        continue
            if not path.exists() or path.read_bytes() != content:
                stale.append(str(path.relative_to(ROOT)))
        else:
            path.write_bytes(content)
    if stale:
        raise SystemExit("Stale outputs: " + ", ".join(stale))
    print(("Verified" if args.check else "Wrote") + f" {len(files)} outputs from committed inputs.")


if __name__ == "__main__":
    main()
