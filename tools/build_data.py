"""Build the two labeled catalogs from a seed and an attributed slice of ESCI titles."""

import argparse
import csv
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import NamedTuple

DATA = Path(__file__).resolve().parents[1] / "src/idneedle_bench/data"
SEED = 1048
PREFIX = ["AX", "RV", "MQ", "DT", "PK", "HZ", "FN", "CB"]
OBJECTS = ["circulation pump", "relay socket", "air filter", "flow sensor", "dial indicator", "inspection lamp"]
USES = ["benchtop", "return line", "service bay", "field kit", "test stand", "utility cabinet", "dry room", "workshop"]
RULES = ("ocr", "hyphen", "leading-zero", "suffix", "superseded", "regional")
OCR = [("8", "B"), ("0", "O"), ("1", "I"), ("5", "S")]
SWAP = dict(zip("B8O0I1S5", "8B0O1I5S", strict=True))


class Attribute(NamedTuple):
    catalog: str
    lexical: str
    paraphrase: str


SPECS = [
    (Attribute("12 V supply", "12 volts", "twelve volts"), Attribute("24 V supply", "24 volts", "twenty-four volts")),
    (
        Attribute("steel case", "steel housing", "ferrous housing"),
        Attribute("plastic case", "plastic housing", "polymer housing"),
    ),
    (
        Attribute("wall bracket included", "wall mounting", "vertical surface mount"),
        Attribute("bench stand included", "bench mounting", "tabletop mount"),
    ),
    (
        Attribute("audible alarm", "audible alert", "warning tone"),
        Attribute("visual alarm", "visual alert", "warning light"),
    ),
    (
        Attribute("indoor enclosure", "indoor use", "interior installation"),
        Attribute("outdoor enclosure", "outdoor use", "exterior installation"),
    ),
    (
        Attribute("analog readout", "analog display", "moving pointer"),
        Attribute("digital readout", "digital display", "numeric screen"),
    ),
]
# These describe the simulated warehouse inventory, never properties of an Amazon product.
KITS = [
    (
        Attribute("circular bin stamp", "circular marking", "round tote marking"),
        Attribute("triangular bin stamp", "triangular marking", "three-sided tote marking"),
    ),
    (
        Attribute("single unit bundle", "single bundle", "packed individually"),
        Attribute("twin unit bundle", "twin bundle", "paired shipment"),
    ),
    (
        Attribute("upper warehouse shelf", "upper shelf", "top rack"),
        Attribute("lower warehouse shelf", "lower shelf", "bottom rack"),
    ),
    (
        Attribute("opaque shipping sleeve", "opaque sleeve", "concealed contents"),
        Attribute("transparent shipping sleeve", "transparent sleeve", "visible contents"),
    ),
]
BASE_FAMILIES = (
    (
        "624",
        "miniature ball bearing",
        (
            ("624", Attribute("open raceways", "open bearing", "uncovered rolling elements")),
            ("624-2Z", Attribute("metal shields on both sides", "metal shields", "two shielded faces")),
            ("624-2RS", Attribute("rubber seals on both sides", "rubber seals", "two elastomer closures")),
        ),
    ),
    (
        "CF-72",
        "duct filter cartridge",
        (
            ("CF-72", Attribute("stainless screen", "stainless screen", "woven wire")),
            ("CF-72-P", Attribute("pleated paper medium", "pleated paper", "folded cellulose")),
            ("CF-72-C", Attribute("activated carbon bed", "activated carbon", "odor adsorbent")),
        ),
    ),
)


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


def drop_separators(code: str) -> str:
    return re.sub(r"[\W_]", "", code)


def tokens(text: str) -> set[str]:
    return set(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))


class Item(NamedTuple):
    code: str
    family: str
    description: str
    title_phrase: str
    rule: str
    attr: Attribute
    alt: bool


def generate(name: str, source: Path, out: Path, seed: int) -> None:
    rng = random.Random(seed)
    groups: list[list[Item]] = []
    for i, (family, title, phrase) in enumerate(families(source, name)):
        a, b, rule = siblings(family, i)
        specs = SPECS if name == "seeded" else KITS
        attrs = list(specs[(i + i // len(RULES)) % len(specs)])
        rng.shuffle(attrs)
        prefix = title + (". " if name == "seeded" else " | Constructed inventory variant: ")
        groups.append(
            [
                Item(code, family, prefix + attr.catalog + ".", phrase, rule, attr, i % 5 == 4)
                for code, attr in zip((a, b), attrs, strict=True)
            ]
        )
    if name == "seeded":
        for family, title, variants in BASE_FAMILIES:
            groups.append(
                [
                    Item(code, family, f"{title.capitalize()}. {attr.catalog}.", title, "base_variant", attr, False)
                    for code, attr in variants
                ]
            )

    ids = {x.code.casefold() for group in groups for x in group}
    if len(ids) != sum(map(len, groups)):
        raise ValueError("Duplicate catalog ID")
    dropped = Counter(drop_separators(x.code.casefold()) for group in groups for x in group)
    key_family: dict[str, str] = {}
    products, queries = [], []
    for group in groups:
        separator_family = len({drop_separators(x.code.casefold()) for x in group}) < len(group)
        for x in group:
            item, family, desc, phrase, rule, attr, alt = x
            products.append(dict(id=item, family=family, description=desc))
            common = dict(target=item, confuser_type=rule)
            plain = drop_separators(item)
            key = drop_separators(item.casefold())
            # Within-family collisions are controls. Across families the same query
            # would silently get conflicting targets in the recoverable pool.
            if key_family.setdefault(key, family) != family:
                raise ValueError(f"{item}: normalized ID collides across families")
            plain_variant = (
                "separator_collision"
                if dropped[key] > 1
                else "separators_dropped"
                if plain != item
                else "unchanged_separator_form"
            )
            scrambled = noise(item)
            collision = scrambled.casefold() != item.casefold() and scrambled.casefold() in ids
            noise_variant = (
                "ocr_collision" if collision else "noisy_lookup" if scrambled != item else "unchanged_lookup"
            )
            for text, variant in [
                (item, "literal"),
                (item.lower(), "lowercase"),
                (plain, plain_variant),
                (f"Part {scrambled}", noise_variant),
                (
                    f"Which entry is marked {item}?" if alt else f"Find the record for {item}",
                    "alt_wording" if alt else "wrapped_id",
                ),
            ]:
                bucket = (
                    "separator_family"
                    if separator_family
                    else "ocr_collision"
                    if variant == "ocr_collision"
                    else "recoverable"
                )
                queries.append(dict(**common, text=text, kind="identifier", variant=variant, id_bucket=bucket))

            others = set().union(*(tokens(other.description) for other in group if other.code != item))
            if not (tokens(attr.lexical) & tokens(desc)) - others:
                raise ValueError(f"{item}: lexical qualifier has no distinguishing token: {attr.lexical}")
            if tokens(attr.paraphrase) & tokens(desc):
                raise ValueError(f"{item}: paraphrase overlaps target description: {attr.paraphrase}")
            for qual, mode, text, variant in [
                (
                    attr.lexical,
                    "lexical",
                    f"Of the {family} options, which is for {attr.lexical}?"
                    if alt
                    else f"{family} with {attr.lexical}",
                    "alt_qualifier" if alt else "family_attribute",
                ),
                (attr.paraphrase, "paraphrase", f"{family} {attr.paraphrase}", "family_paraphrase"),
            ]:
                queries.append(
                    dict(
                        **common,
                        text=text,
                        kind="qualifier",
                        variant=variant,
                        qualifier_mode=mode,
                        qualifier=qual,
                        catalog_attribute=attr.catalog,
                    )
                )
            queries.append(
                dict(**common, text=f"{phrase} with {attr.lexical}", kind="description", variant="description_only")
            )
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
