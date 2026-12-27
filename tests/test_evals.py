import json
from pathlib import Path

from scoring import decide, load, summarise

from contracts_ai import baseline
from contracts_ai.parsing import split_clauses
from contracts_ai.taxonomy import BY_KEY


def test_dataset_is_complete_and_labels_point_inside_the_text():
    test, dev = load("test"), load("dev")
    assert len(test) == 50 and {c["language"] for c in test} == {"en", "fr"}
    assert not {c["title"] for c in test} & {c["title"] for c in dev}
    for contract in test + dev:
        assert set(contract["labels"]) == set(BY_KEY)
        assert all(0 <= a < b <= len(contract["text"]) for g in contract["labels"].values() for a, b in g)
        assert not any(contract["labels"][k] for k in contract["ambiguous"])


def test_scoring_needs_the_right_place_not_just_the_right_type():
    contract = {"id": "x", "language": "en", "ambiguous": ["renewal"],
                "labels": {"liability_cap": [[10, 20]], "insurance": [], "renewal": []}}

    def accuracy(found):
        return summarise(decide(contract, found))["accuracy"]

    assert accuracy({"liability_cap": [(15, 30)]}) == 1.0
    assert accuracy({"liability_cap": [(20, 30)]}) == 0.5
    assert accuracy({}) == 0.5
    assert accuracy({"liability_cap": [(15, 30)], "insurance": [(0, 5)]}) == 0.5
    assert accuracy({"liability_cap": [(15, 30)], "renewal": [(0, 5)]}) == 1.0


def test_published_baseline_is_reproducible():
    rows = [r for c in load("test") for r in decide(c, baseline.extract(split_clauses(c["text"])))]
    published = json.loads((Path(__file__).parents[1] / "evals" / "offline_results.json").read_text())
    assert summarise(rows) == published["baseline"]
