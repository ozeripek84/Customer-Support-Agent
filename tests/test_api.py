import json

import pytest
from fastapi.testclient import TestClient

from support_agent.api import create_app

MAYA, TOM, STAFF = ({"authorization": f"Bearer {t}"} for t in ("demo-maya", "demo-tom", "demo-staff"))


@pytest.fixture
def web(desk, tmp_path):
    def make(*script):
        client = TestClient(create_app(desk(*script), tmp_path / "trace.jsonl"))
        client.__enter__()
        return client

    return make


def say(client, text, who=MAYA, conversation="a"):
    return client.post("/chat", json={"conversation": conversation, "text": text}, headers=who)


def test_who_may_come_in(web):
    client = web("other")
    assert client.post("/chat", json={"conversation": "a", "text": "hi"}).status_code == 401
    assert say(client, "hi", {"authorization": "Bearer guess"}).status_code == 401
    assert say(client, "hi").json()["status"] == "answered"
    assert client.get("/approvals", headers=MAYA).status_code == 403
    assert say(client, "").status_code == 422
    assert say(client, "x" * 1001).status_code == 422


def test_refund_from_question_to_money(web):
    client = web("refund")
    assert say(client, "Refund BK-1001").json()["status"] == "approval"
    assert client.get("/chat/a", headers=TOM).status_code == 404  # not Tom's conversation
    case = client.get("/approvals", headers=STAFF).json()[0]
    assert (case["thread"], case["amount"]) == ("C01.a", 63.5)
    url = f"/approvals/{case['thread']}"
    assert client.post(url, json={"approved": True}, headers=MAYA).status_code == 403
    assert client.post(url, json={"approved": True}, headers=STAFF).json()["status"] == "paid"
    assert client.post(url, json={"approved": True}, headers=STAFF).status_code == 409
    assert client.get("/approvals", headers=STAFF).json() == []
    assert client.get("/chat/a", headers=MAYA).json()["status"] == "paid"


def test_trace_is_written_without_personal_data(web, tmp_path):
    say(web("other"), "hello, I am maya@example.com")
    line = json.loads((tmp_path / "trace.jsonl").read_text())
    assert line["text"] == "hello, I am [email]"
    assert [p["node"] for p in line["path"]] == ["classify", "retrieve", "write", "check", "hello"]


def test_page(web):
    assert "Waiting for approval" in web("other").get("/").text
