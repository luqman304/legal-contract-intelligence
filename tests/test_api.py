import time

import pytest
from conftest import CONTRACT
from fastapi.testclient import TestClient
from test_service import EXTRACTION

from contracts_ai.api import create_api
from contracts_ai.service import get_service


@pytest.fixture
def client(make_service):
    def make(*replies, **changes):
        api = create_api()
        service = make_service(*replies, **changes)
        api.dependency_overrides[get_service] = lambda: service
        return TestClient(api)
    return make


def upload(api, name="a.txt"):
    return api.post("/contracts", files={"file": (name, CONTRACT.encode())})


def test_api_workflow(client):
    api = client(EXTRACTION)
    created = upload(api)
    assert created.status_code == 201
    path = f"/contracts/{created.json()['id']}"
    assert api.get(f"{path}/report").status_code == 409
    assert api.post(f"{path}/analysis").status_code == 202
    for _ in range(100):
        view = api.get(path).json()
        if view["status"] == "analysed":
            break
        time.sleep(0.02)
    assert view["status"] == "analysed" and api.post(f"{path}/analysis").status_code == 409
    for f in view["findings"]:
        body = {"status": "accepted", "reviewer": "Ana"}
        view = api.post(f"{path}/findings/{f['id']}/review", json=body).json()
    assert view["validated"]
    assert "reviewed by a person" in api.get(f"{path}/report").text
    assert api.get(f"{path}/clauses", params={"q": "aggregate liability"}).json()[0]["label"]
    assert api.delete(path).status_code == 204 and api.get(path).status_code == 404


def test_without_a_key_the_rules_read_the_contract(client):
    api = client()
    assert api.get("/status").json() == {"status": "ok", "model_ready": False, "reader": "keyword rules"}
    path = f"/contracts/{upload(api).json()['id']}"
    assert api.post(f"{path}/analysis").status_code == 202
    for _ in range(100):
        if (view := api.get(path).json())["status"] != "analysing":
            break
        time.sleep(0.02)
    assert view["status"] == "analysed" and view["findings"] and view["analysis_cost_usd"] == 0
    answer = api.post(f"{path}/questions", json={"question": "How much notice to terminate?"}).json()
    assert "ten (10) days" in answer["sentences"][0]["citations"][0]["text"]


def test_bad_input(client):
    api = client(max_upload_mb=0)
    assert upload(api).status_code == 422
    assert upload(client(), "a.exe").status_code == 422
    assert client().get("/contracts/nope").status_code == 404
