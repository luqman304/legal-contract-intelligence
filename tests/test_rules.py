"""The reader that runs without a language model."""

import json
from pathlib import Path

import pytest
from conftest import CONTRACT

from contracts_ai.parsing import split_clauses
from contracts_ai.risks import assess
from contracts_ai.rules import RuleReader

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = sorted((ROOT / "samples").glob("*.txt"))


def read(text):
    return RuleReader().extract(split_clauses(text))[0]


@pytest.mark.parametrize("path", SAMPLES, ids=lambda p: p.stem)
def test_every_quote_is_a_literal_slice_of_the_contract(path):
    text = path.read_text()
    findings = read(text)
    assert len(findings) >= 3
    assert all(text[f["start"]:f["end"]] == f["quote"] for f in findings)


def test_facts_come_from_the_quoted_sentence():
    found = {f["type"]: f for f in read(CONTRACT)}
    assert set(found) == {"termination_convenience", "liability_cap", "governing_law"}
    assert found["termination_convenience"]["notice_days"] == 10
    assert found["termination_convenience"]["benefits"] == "both"
    assert "short_notice" in {r.rule for r in assess(list(found.values()))}


def test_a_question_returns_the_right_clause_even_across_languages():
    reader = RuleReader()
    french = next(p for p in SAMPLES if p.stem.endswith("fr"))
    for text, expected in ((CONTRACT, "ten (10) days"), (french.read_text(), "Chacune des parties")):
        answer, cost = reader.answer("How much notice is needed to end the contract?", split_clauses(text))
        assert cost == 0 and expected in answer["sentences"][0]["citations"][0]["text"]
    assert not reader.answer("Zebra?", split_clauses(CONTRACT))[0]["answerable"]


def test_the_page_quotes_the_published_measurement():
    score = json.loads((ROOT / "evals" / "offline_results.json").read_text())["baseline"]
    assert score["decisions"] == 372 and 0.6 < score["recall"] < 0.75  # "miss about 3 clauses in 10"
