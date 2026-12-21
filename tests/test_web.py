"""Tests for the mobile-friendly gym web UI and JSON API (trainer/web.py)."""
from __future__ import annotations

import datetime as dt
import json
import threading
import urllib.error
import urllib.request
from types import SimpleNamespace

import pytest

from trainer.sheets import SheetsStore
from trainer.web import create_server
from tests.test_sheets import FakeSheetsClient, REAL_SHEET1_ROWS, TODAY


def _req(base_url: str, path: str, method: str = "GET", body: dict | None = None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(base_url + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, resp.headers.get("Content-Type", ""), resp.read().decode("utf-8")
    except urllib.error.HTTPError as err:
        return err.code, err.headers.get("Content-Type", ""), err.read().decode("utf-8")


@pytest.fixture()
def web_server():
    client = FakeSheetsClient({
        "Sheet1": REAL_SHEET1_ROWS,
        "Profile": [
            ["field", "value", "notes"],
            ["name", "Kathy", ""],
            ["sex", "Female", ""],
            ["age", "31", ""],
            ["height_cm", "156", ""],
            ["weight_kg", "50", ""],
            ["activity", "very_active", ""],
            ["goal", "cut and bulk", ""],
            ["train_days", "", ""],
        ],
    })
    store = SheetsStore(client, today_fn=lambda: TODAY)
    server = create_server(store, host="127.0.0.1", port=0, today_fn=lambda: TODAY)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", client
    finally:
        server.shutdown()
        server.server_close()


def test_index_and_state(web_server):
    base, _ = web_server
    status, ctype, html = _req(base, "/")
    assert status == 200
    assert "text/html" in ctype
    assert "Trainer Agent" in html

    status, _, raw = _req(base, "/api/state")
    assert status == 200
    data = json.loads(raw)
    assert data["context"]["profile"]["name"] == "Kathy"
    assert data["context"]["today"]["session"] == "Leg"
    assert data["targets"]["protein_g"] == 100
    assert data["llm_ready"] is False
    assert data["progress"]["total_workouts"] == 5
    bench = next(e for e in data["progress"]["exercises"] if e["name"].lower() == "bench press")
    assert bench["first_weight_kg"] == 20.0
    assert bench["best_weight_kg"] == 25.0
    assert bench["weight_delta_pct"] == 25.0

    status, _, raw = _req(base, "/api/progress")
    assert status == 200
    prog = json.loads(raw)
    assert prog["split_counts"] == {"Push": 3, "Leg": 2}
    assert len(prog["session_volume"]) == 5


def test_exercise_lookup_workout_and_meal_logging(web_server):
    base, client = web_server

    status, _, raw = _req(base, "/api/exercise?name=bench%20press")
    assert status == 200
    assert len(json.loads(raw)["history"]) == 3

    status, _, raw = _req(base, "/api/workouts", method="POST", body={
        "session": "Leg",
        "exercises": [{"name": "Glute extension", "sets": [{"weight_kg": 22.5, "reps": 15}] * 3}],
    })
    assert status == 201
    data = json.loads(raw)
    assert data["context"]["today"]["session"] == "Push"
    assert client.tabs["Sheet1"][-2:] == [["2026-12-21", "Leg", "Glute extension"], ["", "", "22.5x15x3"]]

    status, _, raw = _req(base, "/api/meals", method="POST", body={
        "name": "Salmon rice bowl", "kcal": 600, "protein_g": 40, "carbs_g": 65, "fat_g": 18,
    })
    assert status == 201
    data = json.loads(raw)
    assert data["totals"]["protein_g"] == 40
    assert data["remaining"]["protein_g"] == 60


def test_chat_endpoint_with_and_without_llm(web_server):
    base, _ = web_server
    status, _, raw = _req(base, "/api/chat", method="POST", body={"message": "hello"})
    assert status == 503
    assert "ANTHROPIC_API_KEY" in json.loads(raw)["error"]

    # With a fake call_model, chat executes and reset clears history
    client = FakeSheetsClient({"Sheet1": REAL_SHEET1_ROWS})
    store = SheetsStore(client, today_fn=lambda: TODAY)

    def fake_call_model(messages):
        return SimpleNamespace(
            stop_reason="end_turn",
            content=[SimpleNamespace(type="text", text=f"Coach saw {len(messages)} msg(s).")],
        )

    server = create_server(store, call_model=fake_call_model, host="127.0.0.1", port=0, today_fn=lambda: TODAY)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{port}"
        status, _, raw = _req(url, "/api/chat", method="POST", body={"message": "What's today?"})
        assert status == 200
        assert "Coach saw 1 msg(s)." in json.loads(raw)["reply"]

        status, _, _ = _req(url, "/api/chat/reset", method="POST", body={})
        assert status == 200
        status, _, raw = _req(url, "/api/chat", method="POST", body={"message": "Again"})
        assert "Coach saw 1 msg(s)." in json.loads(raw)["reply"]

        # Simple cross-origin POST without application/json is rejected with 415
        status, _, _ = _req(url, "/api/chat/reset", method="POST")
        assert status == 415
    finally:
        server.shutdown()
        server.server_close()
