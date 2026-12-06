"""Build the two labeled catalogs from a seed and an attributed slice of ESCI titles."""

import argparse
import csv
import json
import random
import re
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "src/idneedle_bench/data"
SEED = 1048
PREFIX = ["AX", "RV", "MQ", "DT", "PK", "HZ", "FN", "CB"]
OBJECTS = ["circulation pump", "relay socket", "air filter", "flow sensor", "dial indicator", "inspection lamp"]
USES = ["benchtop", "return line", "service bay", "field kit", "test stand", "utility cabinet", "dry room", "workshop"]
RULES = ("ocr", "hyphen", "leading-zero", "suffix", "superseded", "regional")
OCR = [("8", "B"), ("0", "O"), ("1", "I"), ("5", "S")]
SWAP = dict(zip("B8O0I1S5", "8B0O1I5S", strict=True))
# Each pair has different literal words as well as a paraphrase for querying the attribute.
SPECS = [
    (("12 V supply", "12 volts"), ("24 V supply", "24 volts")),
    (("stainless steel case", "stainless"), ("aluminum case", "aluminum")),
    (("wall bracket included", "wall mounting"), ("bench stand included", "table mounting")),
    (("blue indicator", "blue"), ("amber indicator", "amber")),
    (("indoor enclosure", "indoor use"), ("outdoor enclosure", "outdoor use")),
    (("analog readout", "analog"), ("digital readout", "digital")),
]
KITS = [
    (("red inventory label", "red label"), ("green inventory label", "green label")),
    (("single unit pack", "one unit"), ("twin unit pack", "two units")),
    (("large storage bin", "large bin"), ("small storage bin", "small bin")),
    (("white carton", "white carton"), ("brown carton", "brown carton")),
]


def siblings(base: str, i: int) -> tuple[str, str, str]:
    rule = RULES[i % len(RULES)]
    n = i // len(RULES)
    if rule == "ocr":
        a, b = ("-" + s for s in OCR[n % len(OCR)])
    elif rule == "hyphen":
        a, b = ("-X1", " X1") if n % 2 == 0 else ("-X1", "-X-1")
    elif rule == "leading-zero":
        a, b = "-01", "-1"
    elif rule == "superseded":
        a, b = "-R2", "-R3"
    elif rule == "regional":
        a, b = "-EU", "-AU"
    else:
        a, b = "-K", "-L"
    return base + a, base + b, rule


def families(source: Path, name: str) -> list[tuple[str, str, str]]:
    if name == "seeded":
        return [
            (f"{PREFIX[i % 8]}-{104 + 13 * i}", f"{USES[i % 8]} {OBJECTS[i // 8]}", f"{USES[i % 8]} {OBJECTS[i // 8]}")
            for i in range(len(PREFIX) * len(OBJECTS))
        ]
    result = []
    for line in (source / "esci-titles.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        # Description queries use a title excerpt minus *all* digit-bearing words, never the source model string.
        words = re.findall(
            r"[A-Za-z0-9]+(?:[-/][A-Za-z0-9]+)*", re.sub(re.escape(r["model"]), " ", r["title"], flags=re.I)
        )
        phrase = " ".join(w for w in words if not any(c.isdigit() for c in w))
        if not phrase:
            raise ValueError(f"No usable title words: {r['asin']}")
        result.append((r["model"], r["title"], phrase))
    return result


def noise(s: str) -> str:
    for i in reversed(range(len(s))):
        if s[i] in SWAP:
            return s[:i] + SWAP[s[i]] + s[i + 1 :]
    # Not every code has one of the four glyph pairs. Simulate a dropped separator instead.
    return s.replace("-", "", 1)


def generate(name: str, source: Path, out: Path, seed: int) -> None:
    rng = random.Random(seed)
    products, queries = [], []
    for i, (family, title, phrase) in enumerate(families(source, name)):
        a, b, rule = siblings(family, i)
        specs = SPECS if name == "seeded" else KITS
        # Attribute axis cycles independently of sibling rule; either suffix can carry either attribute.
        attrs = list(specs[(i + i // len(RULES)) % len(specs)])
        rng.shuffle(attrs)
        held = i % 5 == 4
        for item, (attribute, qual) in zip((a, b), attrs, strict=True):
            desc = (
                f"{title}. {attribute}."
                if name == "seeded"
                else f"{title} | Constructed inventory variant: {attribute}."
            )
            products.append(dict(id=item, family=family, description=desc))

            def add(text: str, kind: str, variant: str) -> None:
                queries.append(dict(text=text, target=item, kind=kind, variant=variant, confuser_type=rule))

            add(item, "identifier", "literal")
            add(item.lower(), "identifier", "lowercase")
            add(re.sub("[- ]", "", item), "identifier", "separators_dropped")
            scrambled = noise(item)
            add(f"Part {scrambled}", "identifier", "ocr_collision" if scrambled in (a, b) else "noisy_lookup")
            add(
                (f"Which entry is marked {item}?" if held else f"Find the record for {item}"),
                "identifier",
                "held_out_wording" if held else "wrapped_id",
            )
            add(
                (f"Of the {family} options, which is for {qual}?" if held else f"{family} with {qual}"),
                "qualifier",
                "held_out_qualifier" if held else "family_attribute",
            )
            add(f"{phrase} with {qual}", "description", "description_only")
    rng.shuffle(products)
    rng.shuffle(queries)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "catalog.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "family", "description"], lineterminator="\n")
        w.writeheader()
        w.writerows(products)
    (out / "queries.jsonl").write_text(
        "".join(json.dumps(q, ensure_ascii=False) + "\n" for q in queries), encoding="utf-8"
    )
    print(f"{name}: {len(products)} items, {len(queries)} queries")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--out", type=Path, default=DATA)
    p.add_argument("--source", type=Path, default=DATA / "source")
    p.add_argument("--dataset", choices=["seeded", "esci", "both"], default="both")
    args = p.parse_args()
    for name in ("seeded", "esci") if args.dataset == "both" else [args.dataset]:
        generate(name, args.source, args.out / name, args.seed)


if __name__ == "__main__":
    main()
