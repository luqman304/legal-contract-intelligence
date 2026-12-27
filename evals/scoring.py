"""One definition of 'correct' for every extractor.

A decision is one clause type in one contract. It is correct when the type is absent and nothing was extracted, or
when it is present and at least one extracted passage overlaps an expert-labelled passage. Finding a clause in the
wrong place therefore counts as an error. Types labelled ambiguous for a contract are not scored.
"""

import json
import random
import statistics
from pathlib import Path

DATA = Path(__file__).parent / "data"


def load(split: str) -> list[dict]:
    return [json.loads(line) for line in (DATA / f"{split}.jsonl").read_text().splitlines()]


def overlaps(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def decide(contract: dict, found: dict[str, list]) -> list[dict]:
    rows = []
    for key, gold in contract["labels"].items():
        if key in contract["ambiguous"]:
            continue
        predicted = found.get(key, [])
        located = any(overlaps(p, g) for p in predicted for g in gold)
        rows.append({"contract": contract["id"], "language": contract["language"], "type": key,
                     "present": bool(gold), "predicted": bool(predicted),
                     "correct": located if gold else not predicted})
    return rows


def summarise(rows: list[dict]) -> dict:
    def block(subset: list[dict]) -> dict:
        hits = sum(r["correct"] and r["present"] for r in subset)
        present, predicted = sum(r["present"] for r in subset), sum(r["predicted"] for r in subset)
        return {"accuracy": statistics.fmean(r["correct"] for r in subset), "decisions": len(subset),
                "recall": hits / present if present else None, "precision": hits / predicted if predicted else None}

    contracts = sorted({r["contract"] for r in rows})
    grouped = {c: [r["correct"] for r in rows if r["contract"] == c] for c in contracts}
    rng = random.Random(7)
    means = sorted(
        statistics.fmean(x for c in rng.choices(contracts, k=len(contracts)) for x in grouped[c]) for _ in range(2000)
    )
    return {**block(rows), "ci95": [means[50], means[1949]],
            "by_language": {v: block([r for r in rows if r["language"] == v])
                            for v in sorted({r["language"] for r in rows})},
            "by_type": {t: block([r for r in rows if r["type"] == t]) for t in sorted({r["type"] for r in rows})}}
