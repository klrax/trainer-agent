"""Google Sheets backend for trainer-agent (headless service account auth).

Implements the same Store interface as `trainer/store.py`:
- Workouts live on `Sheet1` (configurable) in the user's 2-row-per-workout memo layout.
- Profile lives on the `Profile` tab (Key / Value / Notes).
- Meals live on the `Meals` tab (Date / Meal / kcal / protein_g / carbs_g / fat_g).

Auth:
- Service account JSON key file (`GOOGLE_SERVICE_ACCOUNT_FILE` or `--service-account`), or
- Inline service account JSON (`GOOGLE_SERVICE_ACCOUNT_JSON`).
Share the target spreadsheet with the service account's `client_email` as Editor.
"""
from __future__ import annotations

import copy
import datetime as dt
import json
import re
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote

from .sheets_format import (
    MEALS_HEADERS,
    PROFILE_HEADERS,
    format_meal_row,
    format_profile_rows,
    format_workout_rows,
    parse_meals_rows,
    parse_profile_rows,
    parse_workouts_rows,
)
from .store import PROFILE_FIELDS

SHEETS_SCOPE = "https://www.googleapis.com/auth/spreadsheets"
SHEETS_API_BASE = "https://sheets.googleapis.com/v4/spreadsheets"
_SHEET_URL_RE = re.compile(r"/spreadsheets/d/([a-zA-Z0-9-_]+)")


def extract_spreadsheet_id(id_or_url: str) -> str:
    """Accept either a raw spreadsheet ID or a full Google Sheets URL."""
    text = id_or_url.strip()
    m = _SHEET_URL_RE.search(text)
    return m.group(1) if m else text


class SheetsClient:
    """Minimal Google Sheets API v4 client authenticated with a service account."""

    def __init__(self, spreadsheet_id: str, session: Any):
        self.spreadsheet_id = extract_spreadsheet_id(spreadsheet_id)
        self._session = session

    @classmethod
    def from_service_account(
        cls,
        spreadsheet_id: str,
        service_account_file: str | Path | None = None,
        *,
        service_account_json: str | None = None,
    ) -> SheetsClient:
        from google.auth.transport.requests import AuthorizedSession
        from google.oauth2 import service_account

        if service_account_json:
            info = json.loads(service_account_json)
            creds = service_account.Credentials.from_service_account_info(info, scopes=[SHEETS_SCOPE])
        elif service_account_file:
            path = Path(service_account_file).expanduser()
            if not path.exists():
                raise FileNotFoundError(f"Service account JSON key not found: {path}")
            creds = service_account.Credentials.from_service_account_file(str(path), scopes=[SHEETS_SCOPE])
        else:
            raise ValueError("Provide service_account_file or service_account_json")
        return cls(spreadsheet_id, AuthorizedSession(creds))

    def _request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        url = f"{SHEETS_API_BASE}/{self.spreadsheet_id}{path}"
        resp = self._session.request(method, url, timeout=30, **kwargs)
        if not resp.ok:
            raise RuntimeError(f"Google Sheets API {method} {path} failed ({resp.status_code}): {resp.text[:300]}")
        return resp.json() if resp.content else {}

    def get_tab_titles(self) -> set[str]:
        data = self._request("GET", "?fields=sheets.properties.title")
        return {s["properties"]["title"] for s in data.get("sheets", [])}

    def add_tab(self, title: str, frozen_rows: int = 1) -> None:
        body = {
            "requests": [
                {
                    "addSheet": {
                        "properties": {
                            "title": title,
                            "gridProperties": {"frozenRowCount": frozen_rows},
                        }
                    }
                }
            ]
        }
        self._request("POST", ":batchUpdate", json=body)

    def read_values(self, range_a1: str) -> list[list[Any]]:
        encoded = quote(range_a1, safe="")
        data = self._request(
            "GET",
            f"/values/{encoded}?valueRenderOption=UNFORMATTED_VALUE&dateTimeRenderOption=FORMATTED_STRING",
        )
        return data.get("values", [])

    def write_values(self, range_a1: str, values: list[list[Any]]) -> None:
        encoded = quote(range_a1, safe="")
        self._request(
            "PUT",
            f"/values/{encoded}?valueInputOption=USER_ENTERED",
            json={"values": values},
        )

    def append_values(self, range_a1: str, values: list[list[Any]]) -> None:
        encoded = quote(range_a1, safe="")
        self._request(
            "POST",
            f"/values/{encoded}:append?valueInputOption=USER_ENTERED&insertDataOption=INSERT_ROWS",
            json={"values": values},
        )


class SheetsStore:
    """Drop-in replacement for `Store` backed by a Google Spreadsheet."""

    def __init__(
        self,
        client: SheetsClient,
        *,
        workouts_tab: str = "Sheet1",
        profile_tab: str = "Profile",
        meals_tab: str = "Meals",
        today_fn: Callable[[], dt.date] = dt.date.today,
    ):
        self.client = client
        self.workouts_tab = workouts_tab
        self.profile_tab = profile_tab
        self.meals_tab = meals_tab
        self._today = today_fn
        self._known_tabs: set[str] | None = None

    @classmethod
    def from_service_account(
        cls,
        spreadsheet_id: str,
        service_account_file: str | Path | None = None,
        *,
        service_account_json: str | None = None,
        workouts_tab: str = "Sheet1",
        profile_tab: str = "Profile",
        meals_tab: str = "Meals",
    ) -> SheetsStore:
        client = SheetsClient.from_service_account(
            spreadsheet_id,
            service_account_file=service_account_file,
            service_account_json=service_account_json,
        )
        return cls(client, workouts_tab=workouts_tab, profile_tab=profile_tab, meals_tab=meals_tab)

    def _ensure_tab(self, title: str, initial_rows: list[list[Any]] | None = None) -> None:
        if self._known_tabs is None:
            self._known_tabs = self.client.get_tab_titles()
        if title not in self._known_tabs:
            self.client.add_tab(title)
            self._known_tabs.add(title)
            if initial_rows:
                self.client.write_values(f"{title}!A1", initial_rows)

    def get_profile(self) -> dict[str, Any] | None:
        self._ensure_tab(self.profile_tab, format_profile_rows({}))
        rows = self.client.read_values(f"{self.profile_tab}!A1:C50")
        profile = parse_profile_rows(rows)
        return copy.deepcopy(profile)

    def update_profile(self, **fields: Any) -> dict[str, Any]:
        unknown = set(fields) - PROFILE_FIELDS
        if unknown:
            raise ValueError(f"unknown profile fields: {sorted(unknown)}")
        self._ensure_tab(self.profile_tab, format_profile_rows({}))
        current = self.get_profile() or {}
        current.update(copy.deepcopy(fields))
        self.client.write_values(f"{self.profile_tab}!A1", format_profile_rows(current))
        return copy.deepcopy(current)

    def log_workout(
        self,
        date: str,
        exercises: list[dict[str, Any]],
        session: str | None = None,
    ) -> None:
        if not exercises:
            raise ValueError("a workout needs at least one exercise")
        self._ensure_tab(self.workouts_tab, [["Date"]])
        rows = format_workout_rows(date, exercises, session=session)
        self.client.append_values(f"{self.workouts_tab}!A:Z", rows)

    def _all_workouts(self) -> list[dict[str, Any]]:
        self._ensure_tab(self.workouts_tab, [["Date"]])
        rows = self.client.read_values(f"{self.workouts_tab}!A:Z")
        return parse_workouts_rows(rows, today=self._today())

    def recent_workouts(self, limit: int = 5) -> list[dict[str, Any]]:
        if limit < 1:
            raise ValueError("limit must be >= 1")
        workouts = sorted(self._all_workouts(), key=lambda w: w["date"])
        return copy.deepcopy(workouts[-limit:])

    def exercise_history(self, name: str, limit: int = 5) -> list[dict[str, Any]]:
        if limit < 1:
            raise ValueError("limit must be >= 1")
        target = name.strip().lower()
        history: list[dict[str, Any]] = []
        for workout in sorted(self._all_workouts(), key=lambda w: w["date"]):
            for exercise in workout["exercises"]:
                if exercise["name"].strip().lower() == target:
                    entry: dict[str, Any] = {
                        "date": workout["date"],
                        "sets": copy.deepcopy(exercise["sets"]),
                    }
                    if "note" in exercise:
                        entry["note"] = exercise["note"]
                    history.append(entry)
        return history[-limit:]

    def log_meal(
        self,
        date: str,
        name: str,
        kcal: float,
        protein_g: float,
        carbs_g: float,
        fat_g: float,
    ) -> dict[str, Any]:
        meal = {
            "date": date,
            "name": name,
            "kcal": kcal,
            "protein_g": protein_g,
            "carbs_g": carbs_g,
            "fat_g": fat_g,
        }
        for key in ("kcal", "protein_g", "carbs_g", "fat_g"):
            if meal[key] < 0:
                raise ValueError(f"{key} must be >= 0, got {meal[key]}")
        self._ensure_tab(self.meals_tab, [list(MEALS_HEADERS)])
        self.client.append_values(f"{self.meals_tab}!A:F", [format_meal_row(meal)])
        return dict(meal)

    def meals_on(self, date: str) -> list[dict[str, Any]]:
        self._ensure_tab(self.meals_tab, [list(MEALS_HEADERS)])
        rows = self.client.read_values(f"{self.meals_tab}!A:F")
        return [m for m in parse_meals_rows(rows, today=self._today()) if m["date"] == date]
