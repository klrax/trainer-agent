"""Tests for Google Sheets parsing, formatting, SheetsStore, and tool integration."""
from __future__ import annotations

import argparse
import datetime as dt
import json
from typing import Any

import pytest

from trainer.cli import build_store
from trainer.sheets import SheetsStore, extract_spreadsheet_id
from trainer.sheets_format import (
    format_sets_cell,
    format_sheet_date,
    format_workout_rows,
    parse_meals_rows,
    parse_profile_rows,
    parse_sets_cell,
    parse_sheet_date,
    parse_workouts_rows,
)
from trainer.tools import run_tool

TODAY = dt.date(2026, 12, 21)

# Exact snapshot of the user's real Sheet1 layout and shorthand notations.
REAL_SHEET1_ROWS = [
    ["Date"],
    ["12/1", "Push", "pull ups", "bench press", "chest fly", "shoulder press", "side raise", "incline press"],
    ["", "", "", "20", "5", "5", "5", "5"],
    ["12/3", "Leg", "inner thigh abductor", "Seated leg press", "Hip thrust", "Bulgarian (both hand)"],
    ["", "", "22.5 x15 , 15 x 20 x 2", "45x 20, 55x20, 65x20", "30x15, 50x15x2", "4+4x12, 4+4x15x2"],
    ["12/6", "Push", "pull ups", "bench press", "incline press", "front raise", "side raise"],
    ["", "", "", "20x15x3", "10x15x3", "3.75x15x3", "3/1 x 15 drop sets x3"],
    ["12/14", "Leg", "Glute extension", "Seated leg curl ", "Inner thigh abductor", "smith Bulgarian squat "],
    ["", "", "20x15x3", "12.5x10x4", "15+22.5+22.5+18.75x10", "20kg x 3"],
    ["12/19", "Push", "Bench press", "Chest fly", "Shoulder press", "Side raise", "Shoulder press machine"],
    ["", "", "20,25,25 x15", "5x15", "5x15", "4x15", "10"],
]


class FakeSheetsClient:
    """In-memory Google Sheets API stand-in for deterministic unit tests."""

    def __init__(self, tabs: dict[str, list[list[Any]]] | None = None):
        self.tabs: dict[str, list[list[Any]]] = {k: [list(r) for r in v] for k, v in (tabs or {}).items()}

    def get_tab_titles(self) -> set[str]:
        return set(self.tabs.keys())

    def add_tab(self, title: str, frozen_rows: int = 1) -> None:
        self.tabs.setdefault(title, [])

    def _tab_name(self, range_a1: str) -> str:
        return range_a1.split("!", 1)[0]

    def read_values(self, range_a1: str) -> list[list[Any]]:
        return [list(r) for r in self.tabs.get(self._tab_name(range_a1), [])]

    def write_values(self, range_a1: str, values: list[list[Any]]) -> None:
        self.tabs[self._tab_name(range_a1)] = [list(r) for r in values]

    def append_values(self, range_a1: str, values: list[list[Any]]) -> None:
        tab = self.tabs.setdefault(self._tab_name(range_a1), [])
        tab.extend([list(r) for r in values])


def test_parse_sheet_date_and_year_wrap():
    assert parse_sheet_date("12/19", today=dt.date(2026, 12, 21)) == "2026-12-19"
    assert parse_sheet_date("12/19", today=dt.date(2027, 1, 5)) == "2026-12-19"
    assert parse_sheet_date("12/19", today=dt.date(2027, 11, 25)) == "2026-12-19"
    assert parse_sheet_date("12/21/26", today=dt.date(2026, 12, 21)) == "2026-12-21"
    assert parse_sheet_date("2026-12-01") == "2026-12-01"
    assert parse_sheet_date("Date") is None
    assert format_sheet_date("2026-12-01") == "2026-12-01"


@pytest.mark.parametrize(
    "raw, expected_sets, has_note",
    [
        ("", [], False),
        ("20x15x3", [{"reps": 15, "weight_kg": 20}] * 3, False),
        ("3.75x15x3", [{"reps": 15, "weight_kg": 3.75}] * 3, False),
        ("5x15", [{"reps": 15, "weight_kg": 5}], False),
        (
            "22.5 x15 , 15 x 20 x 2",
            [{"reps": 15, "weight_kg": 22.5}, {"reps": 20, "weight_kg": 15}, {"reps": 20, "weight_kg": 15}],
            False,
        ),
        (
            "45x 20, 55x20, 65x20",
            [{"reps": 20, "weight_kg": 45}, {"reps": 20, "weight_kg": 55}, {"reps": 20, "weight_kg": 65}],
            False,
        ),
        (
            "30x15, 50x15x2",
            [{"reps": 15, "weight_kg": 30}, {"reps": 15, "weight_kg": 50}, {"reps": 15, "weight_kg": 50}],
            False,
        ),
        (
            "4+4x12, 4+4x15x2",
            [{"reps": 12, "weight_kg": 8}, {"reps": 15, "weight_kg": 8}, {"reps": 15, "weight_kg": 8}],
            True,
        ),
        (
            "15+22.5+22.5+18.75x10",
            [
                {"reps": 10, "weight_kg": 15},
                {"reps": 10, "weight_kg": 22.5},
                {"reps": 10, "weight_kg": 22.5},
                {"reps": 10, "weight_kg": 18.75},
            ],
            False,
        ),
        (
            "20,25,25 x15",
            [{"reps": 15, "weight_kg": 20}, {"reps": 15, "weight_kg": 25}, {"reps": 15, "weight_kg": 25}],
            False,
        ),
        ("3/1 x 15 drop sets x3", [{"reps": 15, "weight_kg": 3}] * 3, True),
        ("20kg x 3", [], True),
        ("20", [], True),
    ],
)
def test_parse_sets_cell_real_notations(raw, expected_sets, has_note):
    sets, note = parse_sets_cell(raw)
    assert sets == expected_sets
    assert (note is not None) is has_note


def test_format_sets_cell_and_round_trip():
    sets = [{"reps": 15, "weight_kg": 30}, {"reps": 15, "weight_kg": 50}, {"reps": 15, "weight_kg": 50}]
    formatted = format_sets_cell(sets)
    assert formatted == "30x15, 50x15x2"
    parsed, note = parse_sets_cell(formatted)
    assert parsed == sets and note is None


def test_parse_real_sheet1_rows():
    workouts = parse_workouts_rows(REAL_SHEET1_ROWS, today=TODAY)
    assert len(workouts) == 5
    assert [w["date"] for w in workouts] == ["2026-12-01", "2026-12-03", "2026-12-06", "2026-12-14", "2026-12-19"]
    assert [w["session"] for w in workouts] == ["Push", "Leg", "Push", "Leg", "Push"]
    dec19 = workouts[-1]
    bench = next(e for e in dec19["exercises"] if e["name"] == "Bench press")
    assert bench["sets"] == [
        {"reps": 15, "weight_kg": 20},
        {"reps": 15, "weight_kg": 25},
        {"reps": 15, "weight_kg": 25},
    ]
    machine = next(e for e in dec19["exercises"] if e["name"] == "Shoulder press machine")
    assert machine["sets"] == [] and machine["note"] == "10"


def test_format_workout_rows_round_trip():
    exercises = [
        {"name": "Bench press", "sets": [{"reps": 10, "weight_kg": 25}] * 3},
        {"name": "Side raise", "sets": [{"reps": 15, "weight_kg": 4}] * 3},
    ]
    rows = format_workout_rows("2026-12-21", exercises, session="Push")
    assert rows == [
        ["2026-12-21", "Push", "Bench press", "Side raise"],
        ["", "", "25x10x3", "4x15x3"],
    ]
    parsed = parse_workouts_rows(rows, today=TODAY)
    assert parsed == [{"date": "2026-12-21", "session": "Push", "exercises": exercises}]


def test_sheets_store_workouts_profile_and_meals():
    client = FakeSheetsClient({"Sheet1": REAL_SHEET1_ROWS})
    store = SheetsStore(client, today_fn=lambda: TODAY)

    # Profile tab auto-created and starts empty
    assert store.get_profile() is None
    assert "Profile" in client.tabs

    saved = store.update_profile(name="Kat", sex="female", age=30, height_cm=165, weight_kg=55,
                                 activity="moderate", goal="maintain", train_days=["Mon", "Wed", "Fri"])
    assert saved["name"] == "Kat" and saved["train_days"] == ["Mon", "Wed", "Fri"]
    assert store.get_profile() == saved

    with pytest.raises(ValueError):
        store.update_profile(unknown_key="nope")

    # History reads real Sheet1 entries (case-insensitive, trimmed)
    abductor = store.exercise_history("Inner thigh abductor")
    assert [h["date"] for h in abductor] == ["2026-12-03", "2026-12-14"]
    assert len(abductor[1]["sets"]) == 4

    # Log a new workout -> appends 2-row pair to Sheet1
    store.log_workout("2026-12-21", [{"name": "Bench press", "sets": [{"reps": 10, "weight_kg": 27.5}] * 3}],
                      session="Push")
    assert client.tabs["Sheet1"][-2:] == [["2026-12-21", "Push", "Bench press"], ["", "", "27.5x10x3"]]
    bench_hist = store.exercise_history("bench press", limit=2)
    assert [h["date"] for h in bench_hist] == ["2026-12-19", "2026-12-21"]

    # Meals tab auto-created and persists meals
    m = store.log_meal("2026-12-21", "chicken breast", 300, 50, 0, 5)
    assert m["name"] == "chicken breast"
    assert store.meals_on("2026-12-21") == [m]
    assert store.meals_on("2026-12-20") == []
    with pytest.raises(ValueError):
        store.log_meal("2026-12-21", "bad", -10, 0, 0, 0)


def test_tools_work_with_sheets_store():
    client = FakeSheetsClient({"Sheet1": REAL_SHEET1_ROWS})
    store = SheetsStore(client, today_fn=lambda: TODAY)
    store.update_profile(sex="female", age=30, height_cm=165, weight_kg=55,
                         activity="moderate", goal="maintain", train_days=["Mon", "Wed", "Fri"])

    ctx_raw, err = run_tool("get_context", {}, store, TODAY)
    assert not err
    ctx = json.loads(ctx_raw)
    assert len(ctx["recent_workouts"]) == 5
    assert ctx["recent_workouts"][-1]["date"] == "2026-12-19"
    # Bench press hit 20, 25, 25 x 15 on 12/19 -> all >= 10 -> 25 + 2.5 = 27.5
    bench = next(e for e in ctx["today"]["exercises"] if e["name"] == "Bench press")
    assert bench["suggested_weight_kg"] == 27.5

    # Weight-only / note-only exercise ("Shoulder press machine": "10") returns None instead of crashing
    out_raw, err = run_tool("suggest_next_weight", {"exercise": "Shoulder press machine", "rep_min": 8, "rep_max": 12},
                            store, TODAY)
    assert not err and json.loads(out_raw)["weight_kg"] is None

    # Logging a workout via tool writes 2 rows with session label to Sheet1
    out_raw, err = run_tool(
        "log_workout",
        {"session": "Leg", "exercises": [{"name": "Hip thrust", "sets": 3, "reps": 15, "weight_kg": 55}]},
        store,
        TODAY,
    )
    assert not err
    assert client.tabs["Sheet1"][-2:] == [["2026-12-21", "Leg", "Hip thrust"], ["", "", "55x15x3"]]


def test_extract_spreadsheet_id_and_cli_validation(tmp_path, monkeypatch):
    monkeypatch.delenv("GOOGLE_SERVICE_ACCOUNT_JSON", raising=False)
    monkeypatch.delenv("GOOGLE_SERVICE_ACCOUNT_FILE", raising=False)
    url = "https://docs.google.com/spreadsheets/d/1-TWkmptygTF2AZ_EetY9zb5NhSjWVTITdXZc4MGCBYk/edit#gid=0"
    assert extract_spreadsheet_id(url) == "1-TWkmptygTF2AZ_EetY9zb5NhSjWVTITdXZc4MGCBYk"
    assert extract_spreadsheet_id("abc123") == "abc123"

    opts = argparse.Namespace(
        data=str(tmp_path / "trainer.json"),
        sheet_id="abc123",
        service_account=None,
        workouts_tab="Sheet1",
        profile_tab="Profile",
        meals_tab="Meals",
    )
    with pytest.raises(SystemExit):
        build_store(opts)


def test_parse_profile_and_meals_helpers():
    assert parse_profile_rows([["Field", "Value", "Notes"], ["name", "", "Your name"]]) is None
    assert parse_profile_rows([["weight_kg", "55,5"], ["height_cm", 165.5]]) == {"weight_kg": 55.5, "height_cm": 165.5}
    assert parse_meals_rows([["Date", "Meal", "kcal", "protein_g", "carbs_g", "fat_g"]]) == []
    # Locale-formatted dates and comma-decimal numbers from Google Sheets parse cleanly
    meals = parse_meals_rows([["12/21/2026", "oats", "350,5", "12,5", 60, "7,2"]], today=TODAY)
    assert meals == [{"date": "2026-12-21", "name": "oats", "kcal": 350.5, "protein_g": 12.5, "carbs_g": 60.0, "fat_g": 7.2}]


def test_real_profile_recomp_and_flexible_rotation():
    real_profile_rows = [
        ["Field", "Value", "Notes"],
        ["name", "Kathy", "Your name"],
        ["sex", "Female", "female or male"],
        ["age", 31, "Years (integer)"],
        ["height_cm", 156, "Height in cm"],
        ["weight_kg", 50, "Weight in kg"],
        ["activity", "very_active", "sedentary, light, moderate, active, very_active"],
        ["goal", "cut and bulk", "cut, recomp (cut and bulk), maintain, bulk"],
        ["train_days", "", "Comma-separated weekdays, e.g. Mon, Wed, Fri"],
        ["experience", "less than 1 year", "e.g. beginner, 2 years"],
        ["injuries", "none", "Lasting injuries (leave blank if none)"],
    ]
    client = FakeSheetsClient({"Sheet1": REAL_SHEET1_ROWS, "Profile": real_profile_rows})
    store = SheetsStore(client, today_fn=lambda: TODAY)

    profile = store.get_profile()
    assert profile["sex"] == "female"
    assert profile["goal"] == "recomp"
    assert "train_days" not in profile

    # Daily targets succeed on 'recomp' with 2.0 g/kg protein
    targets_raw, err = run_tool("get_daily_targets", {}, store, TODAY)
    assert not err
    targets = json.loads(targets_raw)
    assert targets["protein_g"] == 100 and targets["kcal"] > 1800

    # Flexible rotation infers Leg next (after 12/19 Push) with her actual Leg exercises
    ctx_raw, err = run_tool("get_context", {}, store, TODAY)
    assert not err
    ctx = json.loads(ctx_raw)
    assert ctx["today"]["session"] == "Leg"
    names = [e["name"] for e in ctx["today"]["exercises"]]
    assert "Glute extension" in names and "Seated leg curl" in names
    glute = next(e for e in ctx["today"]["exercises"] if e["name"] == "Glute extension")
    assert glute["suggested_weight_kg"] == 22.5  # hit 20x15x3 -> +2.5 kg

    # Fuzzy matching handles hyphens/plurals without conflating distinct implements or non-ASCII names
    assert len(store.exercise_history("pull-up")) == 2
    assert len(store.exercise_history("Shoulder press")) == 2
    assert len(store.exercise_history("Shoulder press machine")) == 1
    from trainer.store import exercise_matches
    assert not exercise_matches("ベンチプレス", "スクワット")
    assert exercise_matches("ベンチプレス", " ベンチプレス ")


def test_flexible_rotation_handles_abac_cycle(tmp_path):
    from trainer.context import build_context
    from trainer.store import Store

    s = Store(tmp_path / "abac.json")
    ex = [{"name": "Bench press", "sets": [{"reps": 8, "weight_kg": 40}] * 3}]
    for i, label in enumerate(["A", "B", "A", "C", "A", "B", "A"]):
        s.log_workout(f"2026-12-{10 + i:02d}", ex, session=label)
    ctx = build_context(s, TODAY)
    assert ctx["today"]["session"] == "C"

    # Recent alternating pattern after an earlier double-A should still alternate to B
    s2 = Store(tmp_path / "alt.json")
    for i, label in enumerate(list("ABAABABABA")):
        s2.log_workout(f"2026-12-{10 + i:02d}", ex, session=label)
    assert build_context(s2, TODAY)["today"]["session"] == "B"

    # Extra repeated workout at the end should not derail Push/Legs alternation
    s3 = Store(tmp_path / "dup.json")
    for i, label in enumerate(["Push", "Legs", "Push", "Legs", "Legs"]):
        s3.log_workout(f"2026-12-{10 + i:02d}", ex, session=label)
    assert build_context(s3, TODAY)["today"]["session"] == "Push"


def test_five_rep_flexible_template_does_not_deload(tmp_path):
    from trainer.context import build_context
    from trainer.store import Store

    s = Store(tmp_path / "5rep.json")
    ex = [{"name": "Squat", "sets": [{"reps": 5, "weight_kg": 80}] * 3}]
    s.log_workout("2026-12-15", ex, session="Leg")
    s.log_workout("2026-12-18", ex, session="Leg")
    ctx = build_context(s, TODAY)
    squat = ctx["today"]["exercises"][0]
    assert squat["reps"] == "3-5"
    assert squat["suggested_weight_kg"] == 82.5

    # Mixed 6, 6, 5 sets should hold weight (neither deload nor prematurely increase)
    s2 = Store(tmp_path / "665.json")
    mixed = [{"name": "Squat", "sets": [{"reps": 6, "weight_kg": 80}, {"reps": 6, "weight_kg": 80}, {"reps": 5, "weight_kg": 80}]}]
    s2.log_workout("2026-12-15", mixed, session="Leg")
    s2.log_workout("2026-12-18", mixed, session="Leg")
    ctx2 = build_context(s2, TODAY)
    squat2 = ctx2["today"]["exercises"][0]
    assert squat2["reps"] == "5-8"
    assert squat2["suggested_weight_kg"] == 80.0

    # Two sessions falling below the 8-12 floor (e.g. 10, 8, 5) must still trigger a 10% deload
    s3 = Store(tmp_path / "deload.json")
    missed = [{"name": "Squat", "sets": [{"reps": 10, "weight_kg": 80}, {"reps": 8, "weight_kg": 80}, {"reps": 5, "weight_kg": 80}]}]
    s3.log_workout("2026-12-15", missed, session="Leg")
    s3.log_workout("2026-12-18", missed, session="Leg")
    ctx3 = build_context(s3, TODAY)
    squat3 = ctx3["today"]["exercises"][0]
    assert squat3["reps"] == "8-12"
    assert squat3["suggested_weight_kg"] == 70.0


def test_lowercase_train_days_preserves_fixed_schedule():
    from trainer.context import build_context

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
            ["train_days", "mon, wed, fri", ""],
        ],
    })
    store = SheetsStore(client, today_fn=lambda: TODAY)
    # 2026-12-22 is a Tuesday -> must be a rest day, not a flexible rotation workout
    tuesday = dt.date(2026, 12, 22)
    ctx = build_context(store, tuesday)
    assert ctx["profile"]["train_days"] == ["Mon", "Wed", "Fri"]
    assert ctx["today"]["session"] is None
    assert ctx["today"]["note"] == "rest day"
