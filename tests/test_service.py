import time

import pytest
from conftest import CONTRACT, finding

from contracts_ai.llm import ModelError
from contracts_ai.parsing import split_clauses
from contracts_ai.risks import assess
from contracts_ai.service import NotFound, Refused, Service

IDS = {word: next(c.id for c in split_clauses(CONTRACT) if word in c.text) for word in ("terminate", "aggregate")}
EXTRACTION = {"findings": [
    finding("termination_convenience", IDS["terminate"], "terminate this Agreement at any time", notice_days=10),
    finding("liability_cap", IDS["aggregate"], "shall not exceed EUR 50,000", benefits="one_party"),
]}


def rules(findings):
    return {f.rule for f in assess(findings)}


def test_full_workflow_from_upload_to_validated_report(make_service):
    service = make_service(EXTRACTION)
    contract_id = service.add("deal.txt", CONTRACT.encode())
    service.analyse(contract_id, "ip")
    view = service.view(contract_id)
    assert {r["rule"] for r in view["risks"]} == {
        "one_sided_cap", "short_notice", "missing_governing_law", "missing_insurance"}
    assert not view["validated"] and "DRAFT" in service.report(contract_id)

    first, second = (f["id"] for f in view["findings"])
    service.review(contract_id, first, "corrected", "Ana", "Ten days of notice.")
    service.review(contract_id, second, "rejected", "Ana", None)
    view = service.view(contract_id)
    report = service.report(contract_id)
    assert view["validated"] and "DRAFT" not in report
    assert "Ten days of notice." in report and "EUR 50,000" not in report
    assert "one_sided_cap" not in {r["rule"] for r in view["risks"]}
    assert "missing_liability_cap" in {r["rule"] for r in view["risks"]}
    assert '"Summary." -> "Ten days of notice."' in view["events"][-2]["detail"]


@pytest.mark.parametrize("status,reviewer,summary", [
    ("approved", "Ana", None), ("accepted", "  ", None), ("corrected", "Ana", " ")])
def test_invalid_reviews_are_refused(make_service, status, reviewer, summary):
    service = make_service(EXTRACTION)
    contract_id = service.add("deal.txt", CONTRACT.encode())
    service.analyse(contract_id, "ip")
    with pytest.raises(ValueError):
        service.review(contract_id, service.view(contract_id)["findings"][0]["id"], status, reviewer, summary)


def test_findings_cannot_be_reviewed_through_another_contract(make_service):
    service = make_service(EXTRACTION)
    first = service.add("a.txt", CONTRACT.encode())
    second = service.add("b.txt", CONTRACT.encode())
    service.analyse(first, "ip")
    with pytest.raises(NotFound):
        service.review(second, service.view(first)["findings"][0]["id"], "accepted", "Ana", None)


def test_analysis_runs_once_and_can_be_retried_after_a_failure(make_service):
    bad = ("max_tokens", {"findings": []})
    service = make_service(bad, bad, EXTRACTION)
    contract_id = service.add("a.txt", CONTRACT.encode())
    with pytest.raises(ModelError):
        service.analyse(contract_id, "ip")
    assert service.view(contract_id)["status"] == "failed"
    assert service.store.spent_today() > 0
    service.analyse(contract_id, "ip")
    with pytest.raises(Refused):
        service.analyse(contract_id, "ip")


def test_budget_and_rate_limit_stop_calls(make_service):
    broke = make_service(EXTRACTION, daily_budget_usd=0.0)
    contract_id = broke.add("a.txt", CONTRACT.encode())
    with pytest.raises(Refused, match="budget"):
        broke.analyse(contract_id, "ip")
    assert not broke.scripted.requests
    limited = make_service(EXTRACTION, requests_per_ip_per_hour=0)
    contract_id = limited.add("a.txt", CONTRACT.encode())
    with pytest.raises(Refused, match="Hourly"):
        limited.analyse(contract_id, "ip")


def test_question_is_answered_from_searched_clauses_only(make_service):
    citation = {"clause_id": IDS["terminate"], "quote": "ten (10) days' prior written notice"}
    service = make_service({"terms": "terminate termination notice"},
                           {"answerable": True, "sentences": [{"text": "Ten days.", "citations": [citation]}]})
    contract_id = service.add("a.txt", CONTRACT.encode())
    answer = service.ask(contract_id, "Quel est le préavis ?", "ip")
    assert answer["answerable"] and IDS["terminate"] in answer["searched"]
    text = service.store.contract(contract_id)["text"]
    cited = answer["sentences"][0]["citations"][0]
    assert text[cited["start"]:cited["end"]] == cited["text"]


def test_search_never_crosses_contracts_and_deletion_removes_everything(make_service):
    service = make_service()
    first = service.add("a.txt", CONTRACT.encode())
    second = service.add("b.txt", CONTRACT.replace("50,000", "77,000").encode())
    assert "50,000" in service.search(first, "aggregate liability exceed")[0].text
    assert "77,000" in service.search(second, "aggregate liability exceed")[0].text
    service.delete(first)
    assert service.index.search(first, "liability") == []
    with pytest.raises(NotFound):
        service.view(first)


def test_expired_contracts_are_deleted_and_the_index_survives_a_restart(make_service, settings):
    service = make_service()
    old = service.add("a.txt", CONTRACT.encode())
    assert Service(settings).search(old, "aggregate liability")
    service.settings = settings.model_copy(update={"retention_hours": 0})
    time.sleep(0.01)
    service.add("b.txt", CONTRACT.encode())
    with pytest.raises(NotFound):
        service.view(old)


def test_risk_rules():
    everything = [finding(k, "c1", "q") for k in ("liability_cap", "governing_law", "insurance")]
    assert rules(everything + [finding("termination_convenience", "c1", "q", notice_days=90)]) == set()
    assert rules([]) == {f"missing_{k}" for k in
                         ("liability_cap", "governing_law", "termination_convenience", "insurance")}
    assert "uncapped_penalty" in rules([finding("penalties", "c1", "q", capped=False)])
    assert "uncapped_penalty" not in rules([finding("penalties", "c1", "q", capped=True)])
    renewal = next(f for f in assess([finding("renewal", "c1", "q", automatic=True, notice_days=90)])
                   if f.rule == "automatic_renewal")
    assert renewal.level == "high"
