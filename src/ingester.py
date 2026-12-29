from datetime import datetime
import json
import os
from pathlib import Path
from zoneinfo import ZoneInfo
from dotenv import load_dotenv
import requests
from .db import save_delay_rows

load_dotenv()

BASE_URL = "https://ir.railcore.tech/v1"
FIXTURE_PATH = Path("data/fixtures/railcore_sample.json")

# Format: (train_no, from_station_or_None, to_station_or_None)
TRACKED_TRAINS: list[tuple[str, str | None, str | None]] = [
    ("17319", "KLBG", "HYB"),
    ("12701", None, None),
    ("11019", None, None),
    ("18520", None, None),
    ("17029", None, None),
    ("22732", None, None),
    ("22231", None, None),
    ("16564", None, None),
    ("22155", None, None),
    ("57155", None, None),
]


def _extract_delay(station: dict) -> int | None:
  for key in (
      "delay_minutes",
      "delay_arrival_minutes",
      "delay_departure_minutes",
  ):
    val = station.get(key)
    if val is not None:
      return val
  return None


def _extract_scheduled(station: dict) -> str | None:
  return station.get("scheduled_arrival") or station.get("scheduled_departure")


def _extract_actual_or_eta(station: dict) -> tuple[str | None, int]:
  actual = station.get("actual_arrival") or station.get("actual_departure")
  if actual:
    return actual, 1
  eta = station.get("eta") or station.get("etd")
  return eta, 0


def _extract_station_seq(station: dict, fallback_idx: int) -> int:
  for key in ("station_seq", "seq", "sequence", "stop_no", "order"):
    val = station.get(key)
    if val is not None:
      try:
        return int(val)
      except (TypeError, ValueError):
        pass
  return fallback_idx


def _extract_distance_km(station: dict) -> float | None:
  for key in (
      "distance_km",
      "distance_from_source",
      "distance_from_origin",
      "distance",
  ):
    val = station.get(key)
    if val is not None:
      try:
        return float(val)
      except (TypeError, ValueError):
        pass
  return None


def _save_fixture_once(train_no: str, payload: dict) -> None:
  if os.getenv("SAVE_FIXTURE") != "1" or FIXTURE_PATH.exists():
    return
  FIXTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
  sanitized = {
      "captured_train_no": str(train_no),
      "payload": payload,
  }
  FIXTURE_PATH.write_text(json.dumps(sanitized, indent=2), encoding="utf-8")


def run_ingestion(
    tracked: list[tuple[str, str | None, str | None]] = TRACKED_TRAINS,
) -> int:
  api_key = (os.getenv("RAILCORE_KEY") or "").strip()
  if not api_key:
    raise ValueError("RAILCORE_KEY is missing from .env")

  ist_today = datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%Y-%m-%d")
  headers = {"X-RailCore-Key": api_key}
  total_inserted = 0

  for train_no, from_stn, to_stn in tracked:
    params = {}
    if from_stn and to_stn:
      params["from"] = from_stn
      params["to"] = to_stn

    try:
      resp = requests.get(
          f"{BASE_URL}/trains/{train_no}/live",
          headers=headers,
          params=params,
          timeout=15,
      )
      try:
        payload = resp.json()
      except ValueError:
        payload = {}

      if resp.status_code != 200 or not payload.get("success"):
        err_msg = (payload.get("error") or {}).get("message") or resp.text[:200]
        print(f"[{train_no}] Skipped ({resp.status_code}): {err_msg}")
        continue

      _save_fixture_once(train_no, payload)

      data = payload.get("data") or {}
      run_date = data.get("journey_date") or ist_today
      stations = data.get("stations") or []

      rows: list[tuple] = []
      for idx, st in enumerate(stations):
        code = st.get("station_code")
        if not code:
          continue
        station_seq = _extract_station_seq(st, idx)
        actual_or_eta, is_actual = _extract_actual_or_eta(st)
        distance_km = _extract_distance_km(st)

        rows.append((
            str(train_no),
            str(run_date),
            station_seq,
            str(code),
            st.get("station_name") or str(code),
            _extract_scheduled(st),
            actual_or_eta,
            _extract_delay(st),
            is_actual,
            distance_km,
            "live",
        ))

      inserted = save_delay_rows(rows)
      total_inserted += inserted
      print(
          f"[{train_no}] date={run_date} | stations={len(rows)} | new"
          f" rows={inserted}"
      )

    except Exception as exc:
      print(f"[{train_no}] Failed: {exc}")

  return total_inserted


if __name__ == "__main__":
  count = run_ingestion()
  print(f"Done. Total new rows inserted: {count}")