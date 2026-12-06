"""Regenerate all reported values from the bundled rankings (never from stored metrics)."""

import argparse
import io
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from idneedle_bench.bench import TITLES, bundled, demo_text
from idneedle_bench.encode import MODELS
from idneedle_bench.metrics import BOOT_REPS, BOOT_SEED, METRICS

ROOT = Path(__file__).resolve().parents[1]
DATE = "2026-12-06"


def pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def finding(data: dict) -> str:
    seed = data["seeded"]
    ids = seed["classes"]["identifier"]["methods"]
    quals = seed["classes"]["qualifier"]["methods"]

    def wrong(method: str) -> str:
        return pct(ids[method]["wrong@1"]["rate"])

    dropped = seed["variants"]["identifier"]["separators_dropped"]
    n = dropped["queries"]
    exact, ngram = (dropped["methods"][m]["hit@1"] for m in ["exact", "ngram"])
    return (
        f"On the seeded catalog ({seed['items']} IDs), the identifier wrong-sibling rate at rank one was "
        f"{wrong(MODELS[0])} for {MODELS[0]}, {wrong('fts5')} for FTS5 BM25, {wrong('rrf')} for hybrid RRF, "
        f"and {wrong('exact+rerank')} for exact ID plus reranking. On qualifier queries, the bare exact column "
        f"returned the right item first {pct(quals['exact']['hit@1']['rate'])} of the time, versus "
        f"{pct(quals['rrf']['hit@1']['rate'])} for RRF. With separators removed, exact lookup hit {exact}/{n} "
        f"targets at rank one; character n-grams hit {ngram}/{n}."
    )


def card(data: dict) -> str:
    lines = [
        f"# Wrong-sibling rate | {DATE}",
        "",
        "Reproduce: `make report`. Rates are percentages of all queries in each class, including abstentions.",
        "The last column compares wrong@1 to the bare exact column in percentage points (paired family-bootstrap 95% interval).",
    ]
    for key, res in data.items():
        lines += ["", f"## {TITLES[key]}"]
        for kind, group in res["classes"].items():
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
    methods = list(data["seeded"]["classes"]["identifier"]["methods"])
    width, height = 885, 125 + 40 * len(methods)
    im = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(im)
    title, body = ImageFont.load_default(size=24), ImageFont.load_default(size=18)
    draw.text((22, 16), "Wrong sibling at rank one", fill=fg, font=title)
    draw.text((22, 50), "Identifier queries only. Each track spans 0 to 100%.", fill=fg, font=body)
    for j, (name, res) in enumerate(data.items()):
        x = 170 + j * 350
        draw.text((x, 85), "Seeded catalog" if name == "seeded" else "ESCI titles + confusers", fill=fg, font=body)
        for i, method in enumerate(methods):
            y = 127 + i * 40
            if not j:
                draw.text((22, y - 11), method, fill=fg, font=body)
            v = res["classes"]["identifier"]["methods"][method]["wrong@1"]["rate"]
            draw.line((x, y, x + 225, y), fill=line, width=2)
            at = round(x + 225 * v)
            draw.ellipse((at - 5, y - 5, at + 5, y + 5), fill=dot)
            draw.text((x + 240, y - 11), pct(v), fill=fg, font=body)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def insert(section: str, value: str, text: str) -> str:
    start, end = f"<!-- {section}:start -->", f"<!-- {section}:end -->"
    left, tail = text.split(start)
    _, right = tail.split(end)
    return f"{left}{start}\n{value}\n{end}{right}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail on stale results instead of writing")
    args = parser.parse_args()
    data = bundled(BOOT_REPS)
    readme = ROOT / "README.md"
    md = insert("finding", finding(data), readme.read_text(encoding="utf-8"))
    md = insert("demo", "```text\n" + demo_text(data) + "\n```", md)
    results = {
        "schema_version": 1,
        "experiment_date": DATE,
        "bootstrap": {"unit": "family", "seed": BOOT_SEED, "replicates": BOOT_REPS, "reference": "exact"},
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
