"""Mobile-friendly gym web UI and JSON API for trainer-agent.

Run locally or against Google Sheets:
    uv run python -m trainer.web --port 8000
    uv run python -m trainer.web --sheet-id "$GOOGLE_SHEET_ID" --workouts-tab "Training Record"
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse

from .cli import build_call_model, build_store
from .coaching import daily_targets, day_totals, remaining
from .context import build_context
from .llm import UsageLog
from .prompts import SYSTEM
from .sheets import SheetsStore
from .store import Store, normalize_exercise_name
from .tools import TOOLS, run_tool
from .turn import respond

STATIC_DIR = Path(__file__).parent / "static"


def compute_progress(workouts: list[dict[str, Any]], today: dt.date) -> dict[str, Any]:
    """Compute PR deltas, per-exercise strength trends, session volume, and consistency calendar data."""
    by_key: dict[str, dict[str, Any]] = {}
    session_volume: list[dict[str, Any]] = []
    split_counts: dict[str, int] = {}
    cutoff_30 = (today - dt.timedelta(days=30)).isoformat()
    workouts_30d = 0

    for w in workouts:
        date_str = str(w.get("date") or "")
        split = str(w.get("session") or "Workout").strip() or "Workout"
        split_counts[split] = split_counts.get(split, 0) + 1
        if date_str >= cutoff_30:
            workouts_30d += 1

        w_vol = 0.0
        w_sets = 0
        for ex in w.get("exercises") or []:
            name = str(ex.get("name") or "").strip()
            sets = [s for s in (ex.get("sets") or []) if s.get("reps", 0) > 0 and s.get("weight_kg", 0) >= 0]
            if not name or not sets:
                continue
            top_w = max(float(s["weight_kg"]) for s in sets)
            est_1rm = round(max(float(s["weight_kg"]) * (1.0 + int(s["reps"]) / 30.0) for s in sets), 1)
            vol = round(sum(float(s["weight_kg"]) * int(s["reps"]) for s in sets), 1)
            w_vol += vol
            w_sets += len(sets)

            key = normalize_exercise_name(name) or name.lower()
            entry = by_key.setdefault(key, {"name": name, "series": []})
            entry["name"] = name  # keep most recent capitalization
            entry["series"].append({
                "date": date_str,
                "top_weight_kg": top_w,
                "est_1rm": est_1rm,
                "volume_kg": vol,
                "sets": len(sets),
            })

        session_volume.append({
            "date": date_str,
            "session": split,
            "volume_kg": round(w_vol, 1),
            "exercise_count": len(w.get("exercises") or []),
            "set_count": w_sets,
        })

    exercises: list[dict[str, Any]] = []
    for entry in by_key.values():
        series = entry["series"]
        first, latest = series[0], series[-1]
        best_w = max(p["top_weight_kg"] for p in series)
        best_1rm = max(p["est_1rm"] for p in series)
        best_vol = max(p["volume_kg"] for p in series)
        w_delta = round(latest["top_weight_kg"] - first["top_weight_kg"], 1)
        w_pct = round((w_delta / first["top_weight_kg"]) * 100, 1) if first["top_weight_kg"] > 0 else 0.0
        e_delta = round(latest["est_1rm"] - first["est_1rm"], 1)
        e_pct = round((e_delta / first["est_1rm"]) * 100, 1) if first["est_1rm"] > 0 else 0.0
        exercises.append({
            "name": entry["name"],
            "sessions": len(series),
            "first_weight_kg": first["top_weight_kg"],
            "latest_weight_kg": latest["top_weight_kg"],
            "best_weight_kg": best_w,
            "weight_delta_kg": w_delta,
            "weight_delta_pct": w_pct,
            "best_1rm": best_1rm,
            "latest_1rm": latest["est_1rm"],
            "e1rm_delta_pct": e_pct,
            "best_volume_kg": best_vol,
            "series": series,
        })

    exercises.sort(key=lambda e: (-e["sessions"], -e["best_weight_kg"], e["name"].lower()))

    return {
        "today": today.isoformat(),
        "total_workouts": len(workouts),
        "workouts_last_30d": workouts_30d,
        "split_counts": split_counts,
        "session_volume": session_volume,
        "exercises": exercises,
    }


class TrainerApp:
    """Thread-safe application state shared across HTTP requests."""

    def __init__(
        self,
        store: Store | SheetsStore,
        *,
        call_model: Callable[[list[dict[str, Any]]], Any] | None = None,
        direct: bool = False,
        today_fn: Callable[[], dt.date] = dt.date.today,
    ):
        self.store = store
        self.call_model = call_model
        self.direct = direct
        self.today_fn = today_fn
        self.messages: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def state(self) -> dict[str, Any]:
        today = self.today_fn()
        ctx = build_context(self.store, today)
        profile = ctx.get("profile")
        targets = None
        if profile:
            try:
                targets = daily_targets(profile)
            except (KeyError, ValueError):
                targets = None
        meals = self.store.meals_on(today.isoformat())
        totals = day_totals(meals)
        rem = remaining(targets, meals) if targets else None
        all_workouts = self.store.recent_workouts(limit=100_000)
        return {
            "context": ctx,
            "targets": targets,
            "meals": meals,
            "totals": totals,
            "remaining": rem,
            "progress": compute_progress(all_workouts, today),
            "llm_ready": self.call_model is not None,
        }

    def log_workout(self, payload: dict[str, Any]) -> dict[str, Any]:
        exercises = payload.get("exercises")
        if not isinstance(exercises, list) or not exercises:
            raise ValueError("exercises must be a non-empty list")
        cleaned: list[dict[str, Any]] = []
        for ex in exercises:
            if not isinstance(ex, dict) or not str(ex.get("name", "")).strip():
                raise ValueError("each exercise must have a name")
            sets_in = ex.get("sets") or []
            if not isinstance(sets_in, list):
                raise ValueError("sets must be a list")
            sets_out = []
            for s in sets_in:
                reps = int(s["reps"])
                weight = float(s["weight_kg"])
                if reps <= 0 or weight < 0:
                    raise ValueError("reps must be > 0 and weight_kg >= 0")
                sets_out.append({"reps": reps, "weight_kg": weight})
            item: dict[str, Any] = {"name": str(ex["name"]).strip(), "sets": sets_out}
            if ex.get("note"):
                item["note"] = str(ex["note"]).strip()
            if sets_out or item.get("note"):
                cleaned.append(item)
        if not cleaned:
            raise ValueError("add at least one set or note before logging")
        date_str = str(payload.get("date") or self.today_fn().isoformat())
        dt.date.fromisoformat(date_str)  # validate ISO date
        session = str(payload.get("session") or "").strip() or None
        with self._lock:
            self.store.log_workout(date_str, cleaned, session=session)
            return self.state()

    def log_meal(self, payload: dict[str, Any]) -> dict[str, Any]:
        name = str(payload.get("name") or "").strip()
        if not name:
            raise ValueError("meal name is required")
        meal = {
            "name": name,
            "kcal": float(payload.get("kcal", 0)),
            "protein_g": float(payload.get("protein_g", 0)),
            "carbs_g": float(payload.get("carbs_g", 0)),
            "fat_g": float(payload.get("fat_g", 0)),
        }
        if any(meal[k] < 0 for k in ("kcal", "protein_g", "carbs_g", "fat_g")):
            raise ValueError("nutrition values must be >= 0")
        date_str = str(payload.get("date") or self.today_fn().isoformat())
        dt.date.fromisoformat(date_str)
        with self._lock:
            self.store.log_meal(
                date_str,
                meal["name"],
                meal["kcal"],
                meal["protein_g"],
                meal["carbs_g"],
                meal["fat_g"],
            )
            return self.state()

    def chat(self, text: str) -> dict[str, Any]:
        if self.call_model is None:
            raise RuntimeError("No LLM configured. Set ANTHROPIC_API_KEY (or pass --provider ollama) to enable Coach Chat.")
        text = text.strip()
        if not text:
            raise ValueError("message cannot be empty")
        tool_calls: list[dict[str, Any]] = []
        today = self.today_fn()

        def execute_tool(name: str, args: dict[str, Any]) -> tuple[str, bool]:
            content, is_error = run_tool(name, args, self.store, today)
            tool_calls.append({"name": name, "args": args, "is_error": is_error})
            return content, is_error

        with self._lock:
            self.messages.append({"role": "user", "content": text})
            result = respond(self.messages, self.call_model, execute_tool, direct=self.direct)
            if result.stopped == "refusal":
                self.messages.pop()
            return {
                "reply": result.text or "",
                "stopped": result.stopped,
                "tool_calls": tool_calls,
                "state": self.state(),
            }

    def reset_chat(self) -> None:
        with self._lock:
            self.messages = []


def _make_handler(app: TrainerApp) -> type[BaseHTTPRequestHandler]:
    index_html = (STATIC_DIR / "index.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        timeout = 15

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, data: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length > 1_000_000:
                raise ValueError("request body too large")
            raw = self.rfile.read(length) if length else b"{}"
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("JSON body must be an object")
            return data

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(index_html)))
                self.end_headers()
                self.wfile.write(index_html)
                return
            if parsed.path == "/api/state":
                try:
                    self._send_json(app.state())
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
                return
            if parsed.path == "/api/progress":
                try:
                    today = app.today_fn()
                    self._send_json(compute_progress(app.store.recent_workouts(limit=100_000), today))
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
                return
            if parsed.path == "/api/exercise":
                qs = parse_qs(parsed.query)
                name = (qs.get("name") or [""])[0].strip()
                if not name:
                    self._send_json({"error": "missing name parameter"}, HTTPStatus.BAD_REQUEST)
                    return
                try:
                    self._send_json({"name": name, "history": app.store.exercise_history(name)})
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
                return
            self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if ctype != "application/json":
                self._send_json({"error": "Content-Type must be application/json"}, HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
                return
            try:
                if parsed.path == "/api/workouts":
                    self._send_json(app.log_workout(self._read_json()), HTTPStatus.CREATED)
                    return
                if parsed.path == "/api/meals":
                    self._send_json(app.log_meal(self._read_json()), HTTPStatus.CREATED)
                    return
                if parsed.path == "/api/chat":
                    body = self._read_json()
                    self._send_json(app.chat(str(body.get("message", ""))))
                    return
                if parsed.path == "/api/chat/reset":
                    app.reset_chat()
                    self._send_json({"ok": True})
                    return
                self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            except RuntimeError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.SERVICE_UNAVAILABLE)
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    return Handler


def create_server(
    store: Store | SheetsStore,
    *,
    call_model: Callable[[list[dict[str, Any]]], Any] | None = None,
    direct: bool = False,
    host: str = "127.0.0.1",
    port: int = 8000,
    today_fn: Callable[[], dt.date] = dt.date.today,
) -> ThreadingHTTPServer:
    app = TrainerApp(store, call_model=call_model, direct=direct, today_fn=today_fn)
    server = ThreadingHTTPServer((host, port), _make_handler(app))
    server.daemon_threads = True
    return server


def main() -> None:
    p = argparse.ArgumentParser(description="Mobile-friendly web UI for trainer-agent.")
    p.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1; use 0.0.0.0 behind a VPN/proxy)")
    p.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    p.add_argument("--provider", choices=("anthropic", "ollama"), default="anthropic")
    p.add_argument("--model", default=None)
    p.add_argument("--effort", choices=("low", "medium", "high"), default="medium")
    p.add_argument("--think", action="store_true")
    p.add_argument("--no-direct", action="store_true")
    p.add_argument("--data", default="data/trainer.json")
    p.add_argument("--sheet-id", default=os.environ.get("GOOGLE_SHEET_ID"))
    p.add_argument("--service-account", default=os.environ.get("GOOGLE_SERVICE_ACCOUNT_FILE"))
    p.add_argument("--workouts-tab", default=os.environ.get("GOOGLE_WORKOUTS_TAB", "Sheet1"))
    p.add_argument("--profile-tab", default=os.environ.get("GOOGLE_PROFILE_TAB", "Profile"))
    p.add_argument("--meals-tab", default=os.environ.get("GOOGLE_MEALS_TAB", "Meals"))
    opts = p.parse_args()

    store = build_store(opts)
    call_model = None
    if opts.provider == "ollama" or os.environ.get("ANTHROPIC_API_KEY"):
        call_model = build_call_model(
            opts.provider, SYSTEM, TOOLS, usage=UsageLog(),
            effort=opts.effort, model=opts.model, think=opts.think,
        )
    server = create_server(
        store,
        call_model=call_model,
        direct=opts.provider == "ollama" and not opts.no_direct,
        host=opts.host,
        port=opts.port,
    )
    print(f"Trainer web UI running at http://{opts.host}:{opts.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
