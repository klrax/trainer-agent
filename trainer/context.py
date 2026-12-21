"""What the get_context tool returns: everything the coach needs at the start of a conversation.

Why one tool: small models (qwen3:1.7b) often skipped get_profile and asked for details that were
already saved. One obvious "call this first" tool is easier for a weak model to pick than two.
To give the coach more starting information later (this week's workouts, today's nutrition,
active injuries...), add fields here; the tool, the prompt and the loop don't change.
"""
from __future__ import annotations

import datetime as dt
from itertools import groupby
from typing import Any

from .coaching import CARDIO, SESSION_EXERCISES, WEEKDAYS, next_weight, session_for
from .store import Store


def build_context(store: Store, today: dt.date) -> dict[str, Any]:
    """Everything the coach needs to start, in one tool result:

        {"date": "2026-11-23", "weekday": "Mon", "profile": {...} or None,
         "today": {"session": "Full body A" or None (rest day / unknown),
                   "exercises": [{"name": "Back squat", "sets": 3, "reps": "5-8",
                                  "suggested_weight_kg": 52.5 or None (no history)}, ...]}}
    """
    profile = store.get_profile()
    context = {
        "date": today.isoformat(),
        "weekday": WEEKDAYS[today.weekday()],
        "profile": profile,
        "today": _todays_plan(store, today, profile),
        "cardio": CARDIO,
    }
    if not profile:   # seen: "no training days yet, let me know when..." and no question. Tell it what to do next.
        context["next_step"] = ("No profile yet. Before planning anything, ask for: sex, age, height, weight, "
                                "activity level, goal, which weekdays they can train, and experience.")
    recent = store.recent_workouts(limit=5)
    if recent:
        context["recent_workouts"] = recent
    return context


def _todays_plan(store: Store, today: dt.date, profile: dict[str, Any] | None) -> dict[str, Any]:
    raw_days = (profile or {}).get("train_days") or []
    train_days = [str(d).strip().capitalize()[:3] for d in raw_days if str(d).strip()]
    if not train_days:
        inferred = _infer_next_rotation(store)
        if inferred is not None:
            return inferred
        return {"session": None, "exercises": [], "note": "no valid training days in the profile yet"}
    try:
        session = session_for(today.isoformat(), train_days)
    except ValueError:
        return {"session": None, "exercises": [], "note": "no valid training days in the profile yet"}
    if session is None:
        return {"session": None, "exercises": [], "note": "rest day"}
    exercises = [
        {"name": name, "sets": sets, "reps": reps, "suggested_weight_kg": _suggested_weight(store, name, reps)}
        for name, sets, reps in SESSION_EXERCISES[session]
    ]
    return {"session": session, "exercises": exercises}


def _infer_rep_range(sets: list[dict[str, Any]]) -> str:
    """Pick a target rep range matching the user's logged reps (e.g. 15 -> '12-15', 5 -> '3-5')."""
    if not sets:
        return "8-12"
    reps = [s["reps"] for s in sets]
    min_r, max_r = min(reps), max(reps)
    if max_r >= 15:
        lo, hi = 12, 15
    elif max_r >= 10:
        lo, hi = 8, 12
    elif max_r >= 6:
        lo, hi = (5, 8) if min_r < 6 else (6, 10)
    elif max_r >= 3:
        lo, hi = 3, 5
    else:
        lo, hi = max(1, min_r), max(3, max_r + 1)
    return f"{min(lo, min_r)}-{hi}"


def _infer_next_rotation(store: Store) -> dict[str, Any] | None:
    """When train_days isn't fixed, infer the next split (e.g. Push -> Leg) and its exercises from recent workouts."""
    labeled = [w for w in store.recent_workouts(limit=10) if w.get("session")]
    if not labeled:
        return None
    seq = [k for k, _ in groupby(w["session"] for w in labeled)]
    next_session: str | None = None
    for k in range(len(seq) - 1, 0, -1):
        suffix = seq[-k:]
        for i in range(len(seq) - 1 - k, -1, -1):
            if seq[i : i + k] == suffix:
                next_session = seq[i + k]
                break
        if next_session is not None:
            break
    if next_session is None:
        next_session = seq[0]
    last_session = seq[-1]
    template = next((w for w in reversed(labeled) if w["session"] == next_session), labeled[-1])
    exercises = []
    for ex in template["exercises"]:
        reps = _infer_rep_range(ex.get("sets", []))
        exercises.append({
            "name": ex["name"],
            "sets": len(ex.get("sets", [])) or 3,
            "reps": reps,
            "suggested_weight_kg": _suggested_weight(store, ex["name"], reps),
        })
    return {
        "session": next_session,
        "exercises": exercises,
        "note": f"inferred next in rotation after {last_session} ({labeled[-1]['date']})",
    }


def _suggested_weight(store: Store, exercise: str, reps: str) -> float | None:
    """next_weight from the last 2 logged sessions. None if there's no history, or for timed
    exercises like "30-60s" that have no weight."""
    low, _, high = reps.partition("-")
    if not (low.isdigit() and high.isdigit()):
        return None
    history = [h["sets"] for h in store.exercise_history(exercise, limit=2) if h["sets"]]
    return next_weight(history, int(low), int(high))
