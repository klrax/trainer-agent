"""Parsing and formatting between trainer-agent data and the Google Sheet layout.

Workouts tab (`Sheet1` by default) uses a 2-row-per-workout memo layout:
    Row 1: Date (e.g. "12/19"), Session (e.g. "Push"), Exercise 1, Exercise 2, ...
    Row 2: "",                  "",                    Sets 1,     Sets 2,     ...

Profile tab:
    Row 1: ["Field", "Value", "Notes"]
    Rows:  one row per PROFILE_FIELDS key.

Meals tab:
    Row 1: ["Date", "Meal", "kcal", "protein_g", "carbs_g", "fat_g"]
    Rows:  one row per logged meal.
"""
from __future__ import annotations

import datetime as dt
import re
from typing import Any

from .coaching import normalize_goal
from .store import PROFILE_FIELDS

PROFILE_ORDER = [
    "name",
    "sex",
    "age",
    "height_cm",
    "weight_kg",
    "activity",
    "goal",
    "train_days",
    "experience",
    "injuries",
]

PROFILE_NOTES = {
    "name": "Your name",
    "sex": "female or male",
    "age": "Years (integer)",
    "height_cm": "Height in cm",
    "weight_kg": "Weight in kg",
    "activity": "sedentary, light, moderate, active, very_active",
    "goal": "cut, recomp (cut and bulk), maintain, bulk",
    "train_days": "Comma-separated weekdays, e.g. Mon, Wed, Fri",
    "experience": "e.g. beginner, 2 years",
    "injuries": "Lasting injuries (leave blank if none)",
}

PROFILE_HEADERS = ["Field", "Value", "Notes"]
MEALS_HEADERS = ["Date", "Meal", "kcal", "protein_g", "carbs_g", "fat_g"]

_NUM = r"\d+(?:\.\d+)?"
_DATE_RE = re.compile(r"^\s*(\d{1,4})[/-](\d{1,2})(?:[/-](\d{1,4}))?\s*$")
_DROP_SET_RE = re.compile(
    rf"^\s*({_NUM})(?:\s*/\s*{_NUM})+\s*(?:kg\s*)?[x×*]\s*(\d+)\s*(?:drop\s*sets?)?\s*(?:[x×*]\s*(\d+))?\s*$",
    re.IGNORECASE,
)
_PLUS_WEIGHTS_RE = re.compile(
    rf"^\s*({_NUM}(?:\s*\+\s*{_NUM})+)\s*(?:kg\s*)?[x×*]\s*(\d+)(?:\s*[x×*]\s*(\d+))?\s*$",
    re.IGNORECASE,
)
_WEIGHT_REPS_SETS_RE = re.compile(
    rf"^\s*({_NUM})\s*(?:kg\s*)?[x×*]\s*(\d+)(?:\s*[x×*]\s*(\d+))?\s*$",
    re.IGNORECASE,
)
_BARE_NUM_RE = re.compile(rf"^\s*({_NUM})\s*(?:kg)?\s*$", re.IGNORECASE)
_WEIGHT_KG_SETS_RE = re.compile(
    rf"^\s*({_NUM})\s*kg\s*[x×*]\s*(\d+)\s*$",
    re.IGNORECASE,
)


def parse_sheet_date(raw: str, today: dt.date | None = None) -> str | None:
    """Parse a date cell ("12/19", "2026-12-19", "2026/12/19", "12/19/2026") to ISO YYYY-MM-DD."""
    text = str(raw).strip()
    if not text:
        return None
    m = _DATE_RE.match(text)
    if not m:
        return None
    a, b, c = int(m.group(1)), int(m.group(2)), int(m.group(3)) if m.group(3) else None
    ref = today or dt.date.today()
    try:
        if c is None:
            # M/D without year: infer year; a logged date is never in the future.
            candidate = dt.date(ref.year, a, b)
            if candidate > ref:
                candidate = dt.date(ref.year - 1, a, b)
            return candidate.isoformat()
        if a > 31:
            return dt.date(a, b, c).isoformat()
        year = c
        if year < 100:
            year = 2000 + year if year <= (ref.year % 100) + 10 else 1900 + year
        return dt.date(year, a, b).isoformat()
    except ValueError:
        return None


def format_sheet_date(iso_date: str) -> str:
    """Format ISO YYYY-MM-DD, preserving the year so past workouts never shift across years."""
    return dt.date.fromisoformat(iso_date).isoformat()


def _clean_num(val: float) -> int | float:
    return int(val) if val.is_integer() else val


def _to_float(val: Any) -> float:
    if isinstance(val, (int, float)):
        return float(val)
    return float(str(val).strip().replace(",", "."))


def _parse_segment(seg: str) -> tuple[list[dict[str, Any]], bool]:
    """Parse a single comma-delimited segment. Returns (sets, has_note)."""
    s = seg.strip()
    if not s:
        return [], False

    # Drop sets, e.g. "3/1 x 15 drop sets x3" -> primary weight 3, 15 reps, 3 sets (keep note)
    m = _DROP_SET_RE.match(s)
    if m:
        w = _clean_num(float(m.group(1)))
        reps = int(m.group(2))
        count = int(m.group(3)) if m.group(3) else 1
        return [{"reps": reps, "weight_kg": w} for _ in range(count)], True

    # Explicit "20kg x 3" (weight + sets, reps unspecified) -> keep as note only so next_weight isn't skewed
    if _WEIGHT_KG_SETS_RE.match(s):
        return [], True

    # Plus-separated weights, e.g. "4+4x12" (both hands = 8 kg) or "15+22.5+22.5+18.75x10" (4 sets)
    m = _PLUS_WEIGHTS_RE.match(s)
    if m:
        weights = [_clean_num(float(x)) for x in re.split(r"\s*\+\s*", m.group(1))]
        reps = int(m.group(2))
        count = int(m.group(3)) if m.group(3) else 1
        if len(weights) == 2 and weights[0] == weights[1]:
            total_w = _clean_num(float(weights[0] + weights[1]))
            return [{"reps": reps, "weight_kg": total_w} for _ in range(count)], True
        sets = [{"reps": reps, "weight_kg": w} for w in weights for _ in range(count)]
        return sets, False

    # Standard "weight x reps [x sets]", e.g. "20x15x3", "5x15", "22.5 x15"
    m = _WEIGHT_REPS_SETS_RE.match(s)
    if m:
        w = _clean_num(float(m.group(1)))
        reps = int(m.group(2))
        count = int(m.group(3)) if m.group(3) else 1
        return [{"reps": reps, "weight_kg": w} for _ in range(count)], False

    return [], True


def parse_sets_cell(raw: str) -> tuple[list[dict[str, Any]], str | None]:
    """Parse a freeform Sheet1 set cell into (sets, note).

    Examples:
        "20x15x3"                 -> ([{"reps": 15, "weight_kg": 20}] * 3, None)
        "22.5 x15 , 15 x 20 x 2"  -> ([15@22.5, 20@15, 20@15], None)
        "20,25,25 x15"            -> ([15@20, 15@25, 15@25], None)
        "4+4x12, 4+4x15x2"        -> ([12@8, 15@8, 15@8], "4+4x12, 4+4x15x2")
        "15+22.5+22.5+18.75x10"   -> ([10@15, 10@22.5, 10@22.5, 10@18.75], None)
        "3/1 x 15 drop sets x3"   -> ([15@3, 15@3, 15@3], "3/1 x 15 drop sets x3")
        "20kg x 3"                -> ([], "20kg x 3")
        "10"                      -> ([], "10")
        ""                        -> ([], None)
    """
    text = str(raw).strip()
    if not text:
        return [], None

    segments = [seg.strip() for seg in text.split(",") if seg.strip()]
    sets: list[dict[str, Any]] = []
    pending_weights: list[int | float] = []
    has_note = False

    for seg in segments:
        bare = _BARE_NUM_RE.match(seg)
        if bare:
            pending_weights.append(_clean_num(float(bare.group(1))))
            continue

        seg_sets, seg_note = _parse_segment(seg)
        if seg_note:
            has_note = True

        if pending_weights and seg_sets:
            # Pattern like "20,25,25 x15": apply the parsed reps to the leading bare weights.
            shared_reps = seg_sets[0]["reps"]
            for w in pending_weights:
                sets.append({"reps": shared_reps, "weight_kg": w})
            pending_weights.clear()
        elif pending_weights:
            has_note = True
            pending_weights.clear()

        sets.extend(seg_sets)

    if pending_weights:
        has_note = True

    return sets, (text if has_note else None)


def format_sets_cell(sets: list[dict[str, Any]]) -> str:
    """Format structured sets back into compact Sheet1 shorthand (e.g. '20x15x3' or '30x15, 50x15x2')."""
    if not sets:
        return ""
    groups: list[tuple[int | float, int, int]] = []
    for s in sets:
        w = _clean_num(float(s["weight_kg"]))
        r = int(s["reps"])
        if groups and groups[-1][0] == w and groups[-1][1] == r:
            groups[-1] = (w, r, groups[-1][2] + 1)
        else:
            groups.append((w, r, 1))
    parts = [f"{w:g}x{r}x{n}" if n > 1 else f"{w:g}x{r}" for w, r, n in groups]
    return ", ".join(parts)


def parse_workouts_rows(rows: list[list[Any]], today: dt.date | None = None) -> list[dict[str, Any]]:
    """Parse Sheet1 2-row-per-workout layout into a list of workout dicts."""
    workouts: list[dict[str, Any]] = []
    i = 0
    while i < len(rows):
        row = rows[i]
        first_cell = str(row[0]).strip() if row else ""
        date = parse_sheet_date(first_cell, today=today)
        if date is None:
            i += 1
            continue

        session = str(row[1]).strip() if len(row) > 1 else ""
        # Check if the next row is the paired values row (empty date cell)
        values_row: list[Any] = []
        if i + 1 < len(rows):
            next_first = str(rows[i + 1][0]).strip() if rows[i + 1] else ""
            if parse_sheet_date(next_first, today=today) is None:
                values_row = rows[i + 1]
                i += 2
            else:
                i += 1
        else:
            i += 1

        exercises: list[dict[str, Any]] = []
        for col in range(2, len(row)):
            name = str(row[col]).strip()
            if not name:
                continue
            raw_val = str(values_row[col]).strip() if col < len(values_row) else ""
            sets, note = parse_sets_cell(raw_val)
            entry: dict[str, Any] = {"name": name, "sets": sets}
            if note:
                entry["note"] = note
            exercises.append(entry)

        if exercises:
            workout: dict[str, Any] = {"date": date, "exercises": exercises}
            if session:
                workout["session"] = session
            workouts.append(workout)

    return workouts


def format_workout_rows(date: str, exercises: list[dict[str, Any]], session: str | None = None) -> list[list[str]]:
    """Format one workout as a 2-row pair for appending to Sheet1."""
    header_row = [format_sheet_date(date), session or ""] + [e["name"] for e in exercises]
    values_row = ["", ""] + [format_sets_cell(e.get("sets", [])) or str(e.get("note", "")) for e in exercises]
    return [header_row, values_row]


def parse_profile_rows(rows: list[list[Any]]) -> dict[str, Any] | None:
    """Parse the Profile tab (Field | Value | Notes) into a profile dict, or None if empty."""
    profile: dict[str, Any] = {}
    for row in rows:
        if not row:
            continue
        key = str(row[0]).strip()
        if key not in PROFILE_FIELDS:
            continue
        val = str(row[1]).strip() if len(row) > 1 else ""
        if not val:
            continue
        if key == "age":
            profile[key] = int(_to_float(val))
        elif key in ("height_cm", "weight_kg"):
            profile[key] = _clean_num(_to_float(val))
        elif key == "train_days":
            days = [d.strip().capitalize()[:3] for d in re.split(r"[,\s]+", val) if d.strip()]
            if days:
                profile[key] = days
        elif key == "sex":
            profile[key] = val.lower()
        elif key == "activity":
            profile[key] = val.lower()
        elif key == "goal":
            profile[key] = normalize_goal(val)
        else:
            profile[key] = val
    return profile or None


def format_profile_rows(profile: dict[str, Any]) -> list[list[Any]]:
    """Format a profile dict into rows for the Profile tab (including header + notes)."""
    rows: list[list[Any]] = [list(PROFILE_HEADERS)]
    for key in PROFILE_ORDER:
        val = profile.get(key)
        if val is None:
            cell: Any = ""
        elif key == "train_days" and isinstance(val, list):
            cell = ", ".join(val)
        else:
            cell = val
        rows.append([key, cell, PROFILE_NOTES[key]])
    return rows


def parse_meals_rows(rows: list[list[Any]], today: dt.date | None = None) -> list[dict[str, Any]]:
    """Parse the Meals tab into a list of meal dicts."""
    meals: list[dict[str, Any]] = []
    for row in rows:
        if len(row) < 6:
            continue
        date = parse_sheet_date(str(row[0]), today=today)
        if not date:
            continue
        try:
            meals.append({
                "date": date,
                "name": str(row[1]).strip(),
                "kcal": _to_float(row[2]),
                "protein_g": _to_float(row[3]),
                "carbs_g": _to_float(row[4]),
                "fat_g": _to_float(row[5]),
            })
        except (ValueError, TypeError):
            continue
    return meals


def format_meal_row(meal: dict[str, Any]) -> list[Any]:
    """Format a single meal dict as a row for the Meals tab."""
    return [meal["date"], meal["name"], meal["kcal"], meal["protein_g"], meal["carbs_g"], meal["fat_g"]]
