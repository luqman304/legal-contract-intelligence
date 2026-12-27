import anthropic
import httpx
import pytest
from conftest import CONTRACT, ScriptedClient, finding

from contracts_ai.llm import ContractModel, ModelError, find_passage, locate
from contracts_ai.parsing import split_clauses

CLAUSES = split_clauses(CONTRACT)
BY_ID = {c.id: c for c in CLAUSES}
TERMINATION = next(c for c in CLAUSES if "terminate" in c.text)
LIABILITY = next(c for c in CLAUSES if "aggregate" in c.text)


def test_quote_is_located_exactly_despite_whitespace_and_quote_marks():
    passage = locate("without   cause upon ten (10) days’ prior\nwritten notice", TERMINATION)
    assert passage.text == "without cause upon ten (10) days' prior written notice"
    assert CONTRACT[passage.start:passage.end] == passage.text


@pytest.mark.parametrize("quote", ["upon thirty (30) days' prior written notice", "notice", ""])
def test_changed_or_trivial_quotes_are_not_located(quote):
    assert locate(quote, TERMINATION) is None


def test_right_quote_with_wrong_clause_id_is_repaired():
    assert find_passage("shall not exceed EUR 50,000", TERMINATION.id, BY_ID).clause_id == LIABILITY.id
    assert find_passage("shall not exceed EUR 50,000", "c999", BY_ID).clause_id == LIABILITY.id


def test_extraction_drops_invented_quotes_and_duplicates(settings):
    real = finding("liability_cap", LIABILITY.id, "shall not exceed EUR 50,000")
    client = ScriptedClient({"findings": [
        real, real, finding("insurance", LIABILITY.id, "The Supplier shall maintain insurance of EUR 1,000,000")]})
    verified, rejected, cost = ContractModel(settings, client).extract(CLAUSES)
    assert [f["type"] for f in verified] == ["liability_cap"]
    assert [f["type"] for f in rejected] == ["insurance"]
    assert cost == pytest.approx((1000 * 0.10 + 200 * 0.50) / 1e6)


def test_answer_removes_sentences_without_a_real_citation(settings):
    good = {"clause_id": TERMINATION.id, "quote": "at any time without cause"}
    client = ScriptedClient({"answerable": True, "sentences": [
        {"text": "Ten days.", "citations": [good]},
        {"text": "Invented.", "citations": [good, {"clause_id": TERMINATION.id, "quote": "a fee of EUR 9,000 is due"}]},
        {"text": "Uncited.", "citations": []}]})
    answer, _ = ContractModel(settings, client).answer("How much notice?", CLAUSES)
    assert [s["text"] for s in answer["sentences"]] == ["Ten days."]
    assert answer["removed_sentences"] == 2


def test_unanswerable_question_returns_nothing(settings):
    client = ScriptedClient({"answerable": False, "sentences": [{"text": "Maybe.", "citations": []}]})
    answer, _ = ContractModel(settings, client).answer("Who owns the patents?", CLAUSES)
    assert answer == {"answerable": False, "sentences": [], "removed_sentences": 0}


def test_truncated_answer_is_retried_then_fails_with_its_cost(settings):
    empty = {"findings": []}
    assert ContractModel(settings, ScriptedClient(("max_tokens", empty), empty)).extract(CLAUSES)[0] == []
    with pytest.raises(ModelError) as caught:
        ContractModel(settings, ScriptedClient(("max_tokens", empty), ("max_tokens", empty))).extract(CLAUSES)
    assert caught.value.cost > 0


def test_service_errors_become_readable(settings):
    request = httpx.Request("POST", "https://example.test")
    for error in (anthropic.APIConnectionError(request=request),
                  anthropic.AuthenticationError("bad", response=httpx.Response(401, request=request), body=None)):
        with pytest.raises(ModelError):
            ContractModel(settings, ScriptedClient(error)).extract(CLAUSES)


def test_a_key_is_required(settings):
    with pytest.raises(ModelError, match="ANTHROPIC_API_KEY"):
        ContractModel(settings)
