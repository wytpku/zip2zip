"""Deterministic shipment-audit prompts for the Zip2Zip++ request-state checks."""

MANIFEST_LENGTHS = (256, 512, 1024)
_DIRECTIONS = ("north", "south", "east", "west", "upper", "lower")
_PLACES = ("gate", "bridge", "road", "yard", "field", "bank", "mill")
_INSTRUCTIONS = (
    "Review the shipment manifest below. Each row lists a crate number, its packed "
    "weight in grams, and the delivery zone. Report the three heaviest crates with "
    "their zones, and give the difference between the largest and smallest weights."
)
_INSPECTION = (
    "\nInspection note: weigh any damaged crate twice. A damaged crate needs a "
    "second scale reading. Compare the second scale reading with the first before signing."
)


def _manifest(tokenizer, size, label, batch_number, inspection=False):
    header = f"{label}\n{_INSTRUCTIONS}\ncrate,grams,zone"
    footer = (_INSPECTION if inspection else "") + f"\nShipment label: {label}"
    rows = []

    def encode():
        body = "".join(f"\n{crate},{grams}, {zone}" for crate, grams, zone in rows)
        return tokenizer.encode(header + body + footer, add_special_tokens=False).ids

    # Keep whole rows. Phi tokenizes decimal digits individually, so extending
    # real weight fields by a digit can use the remainder of the source budget.
    source = encode()
    while len(source) < size:
        index = len(rows)
        crate = 1000 + batch_number * 200 + index
        grams = 120 + (index * 79 + batch_number * 43) % 870
        zone = f"{_DIRECTIONS[index % len(_DIRECTIONS)]} {_PLACES[index % len(_PLACES)]}"
        rows.append([crate, grams, zone])
        candidate = encode()
        if len(candidate) > size:
            rows.pop()
            break
        source = candidate

    if not rows:
        raise ValueError(f"{size} tokens do not accommodate a manifest row")
    for i in range(size - len(source)):
        row = rows[i % len(rows)]
        row[1] = row[1] * 10 + (i + batch_number) % 10
    source = encode()
    if len(source) != size:
        raise ValueError(f"Expected {size} source tokens, tokenizer produced {len(source)}")
    return source


def build_long_sources(tokenizer, n):
    """Return A/B manifests of exactly n base tokens and an n+128 stressor."""
    if n not in MANIFEST_LENGTHS:
        raise ValueError("Supported manifest sizes are 256, 512, and 1024 base tokens")
    return {
        "A": _manifest(tokenizer, n, "red cat", 0),
        "B": _manifest(tokenizer, n, "red dog", 1),
        "long_A": _manifest(tokenizer, n + 128, "red cat", 2, inspection=True),
    }
