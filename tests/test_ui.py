from pathlib import Path

import pytest
from starlette.testclient import TestClient
from streamlit.testing.v1 import AppTest
from test_service import EXTRACTION

import contracts_ai.service
from contracts_ai.app import app

UI = str(Path(contracts_ai.service.__file__).with_name("ui.py"))


@pytest.fixture
def page(make_service, monkeypatch):
    def make(*replies):
        service = make_service(*replies)
        monkeypatch.setattr(contracts_ai.service, "get_service", lambda: service)
        return AppTest.from_file(UI, default_timeout=20).run(), service
    return make


def button(page, text):
    return next(b for b in page.button if b.label.startswith(text))


def test_without_a_key_the_samples_can_be_opened_and_searched(page):
    ui, _ = page()
    assert not ui.exception and "not connected" in ui.warning[0].value
    for label in ("English sample", "French sample"):
        button(ui, label).click().run()
        assert not ui.exception
        assert button(ui, "Extract").disabled and button(ui, "Ask").disabled
        next(t for t in ui.text_input if t.label == "Search the clauses").input("indemnité liability").run()
        assert not ui.exception and "best matches" in " ".join(c.value for c in ui.caption)
        button(ui, "Open another").click().run()


def test_review_in_the_interface(page):
    from conftest import CONTRACT

    ui, service = page(EXTRACTION)
    ui.session_state["contract"] = contract_id = service.add("a.txt", CONTRACT.encode())
    ui.run()
    button(ui, "Extract").click().run()
    assert not ui.exception and button(ui, "Accept").disabled
    next(t for t in ui.text_input if t.label.startswith("Your name")).input("Ana").run()
    button(ui, "Accept").click().run()
    ui.text_area[1].input("A better summary").run()
    button(ui, "Save correction").click().run()
    assert not ui.exception
    view = service.view(contract_id)
    assert view["validated"] and view["findings"][1]["summary"] == "A better summary"


def test_one_process_serves_health_api_and_interface():
    with TestClient(app) as client:
        assert client.get("/healthz").text == "ok"
        assert client.get("/api/status").json()["status"] == "ok"
        assert "<html" in client.get("/").text
