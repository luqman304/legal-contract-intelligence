"""Measure what needs no language model: clause retrieval and the keyword baseline.

    python evals/run_offline.py                 # keyword baseline and BM25, a few seconds
    python evals/run_offline.py --dense         # also compares dense and hybrid search, about a minute
    python evals/run_offline.py --split dev     # prints only
"""

import argparse
import json
import statistics
import time
from pathlib import Path

from scoring import decide, load, overlaps, summarise

from contracts_ai import baseline
from contracts_ai.config import get_settings
from contracts_ai.index import ClauseIndex
from contracts_ai.parsing import split_clauses
from contracts_ai.taxonomy import BY_KEY


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("test", "dev"), default="test")
    parser.add_argument("--dense", action="store_true")
    args = parser.parse_args()
    contracts = load(args.split)
    parsed = {c["id"]: split_clauses(c["text"]) for c in contracts}
    rows = [r for c in contracts for r in decide(c, baseline.extract(parsed[c["id"]]))]
    results = {"baseline": summarise(rows), "retrieval": {}}

    started = time.time()
    index = ClauseIndex(dense_model=get_settings().dense_model if args.dense else None)
    for contract in contracts:
        index.add(contract["id"], parsed[contract["id"]])
    print(f"indexed {sum(map(len, parsed.values()))} clauses in {time.time() - started:.0f}s", flush=True)

    for mode in ("bm25", "dense", "hybrid") if args.dense else ("bm25",):
        recalls = {k: [] for k in (1, 3, 5, 8)}
        timings = []
        for contract in contracts:
            spans = {c.id: (c.start, c.end) for c in parsed[contract["id"]]}
            for key, gold in contract["labels"].items():
                if not gold:
                    continue
                kind = BY_KEY[key]
                query = kind.query_fr if contract["language"] == "fr" else kind.query_en
                t = time.perf_counter()
                hits = index.search(contract["id"], query, 8, mode)
                timings.append(time.perf_counter() - t)
                good = [any(overlaps(spans[h], g) for g in gold) for h in hits]
                for k, values in recalls.items():
                    values.append(any(good[:k]))
        results["retrieval"][mode] = {f"recall@{k}": statistics.fmean(v) for k, v in recalls.items()} | {
            "queries": len(timings), "median_ms": round(1000 * statistics.median(timings), 1)}
    if args.split == "test" and args.dense:
        Path(__file__).with_name("offline_results.json").write_text(json.dumps(results, indent=1) + "\n")
    print(json.dumps(results["retrieval"], indent=1))
    b = results["baseline"]
    print({k: b[k] for k in ("accuracy", "ci95", "decisions", "recall", "precision")}, b["by_language"])


if __name__ == "__main__":
    main()
