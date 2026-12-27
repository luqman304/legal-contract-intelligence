"""Score the language model on the labelled contracts. Needs ANTHROPIC_API_KEY.

    python evals/run_model.py --split dev      # tune prompts here
    python evals/run_model.py                  # final test run, writes evals/results.json
    python evals/run_model.py --limit 2        # smoke test, writes nothing
"""

import argparse
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

from scoring import decide, load, summarise

from contracts_ai.config import get_settings
from contracts_ai.llm import ContractModel, ModelError
from contracts_ai.parsing import split_clauses


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("test", "dev"), default="test")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-usd", type=float, default=3.0)
    args = parser.parse_args()
    settings = get_settings()
    model = ContractModel(settings)
    contracts = load(args.split)[: args.limit]
    spent = 0.0

    def run(contract: dict) -> dict:
        if spent > args.max_usd:
            return {"id": contract["id"], "error": "budget reached", "found": {}, "cost": 0, "seconds": 0}
        started = time.perf_counter()
        try:
            verified, rejected, cost = model.extract(split_clauses(contract["text"]))
        except ModelError as exc:
            return {"id": contract["id"], "error": str(exc), "found": {}, "cost": exc.cost, "seconds": 0}
        found: dict[str, list] = {}
        for f in verified:
            found.setdefault(f["type"], []).append([f["start"], f["end"]])
        return {"id": contract["id"], "found": found, "verified": len(verified), "rejected": len(rejected),
                "cost": cost, "seconds": time.perf_counter() - started}

    outcomes = []
    with ThreadPoolExecutor(4) as pool:
        for outcome in pool.map(run, contracts):
            spent += outcome["cost"]
            outcomes.append(outcome)
            print(outcome["id"], outcome.get("error") or f"{outcome['verified']} found", flush=True)
    failed = [o["id"] for o in outcomes if "error" in o]
    rows = [r for c, o in zip(contracts, outcomes, strict=True) for r in decide(c, o["found"])]
    quotes = sum(o.get("verified", 0) + o.get("rejected", 0) for o in outcomes)
    results = {
        "date": date.today().isoformat(), "model": settings.model, "effort": settings.effort, "split": args.split,
        "extraction": summarise(rows), "failed_contracts": failed,
        "unverifiable_quotes": sum(o.get("rejected", 0) for o in outcomes) / quotes if quotes else None,
        "cost_usd": round(spent, 4),
        "median_seconds": round(statistics.median([o["seconds"] for o in outcomes]), 1),
        "errors": [r for r in rows if not r["correct"]],
    }
    summary = {k: v for k, v in results.items() if k != "errors"}
    print(json.dumps(summary, indent=1))
    if args.split == "test" and args.limit is None:
        if failed:
            raise SystemExit("Not written: some contracts failed.")
        Path(__file__).with_name("results.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
