from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3
from typing import Any, Optional

from dotenv import load_dotenv
import joblib
from langchain_core.tools import tool
import pandas as pd
from pydantic import BaseModel, Field
import requests

from .db import DEFAULT_DB_PATH, get_connection

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent
RAILCORE_BASE_URL = os.getenv("RAILCORE_BASE_URL", "https://ir.railcore.tech")
ROUTES_PATH = Path(
    os.getenv("TRAIN_ROUTES_PATH", str(ROOT_DIR / "data" / "train_routes.json"))
)
MODEL_PATH = Path(
    os.getenv("DELAY_MODEL_PATH", str(ROOT_DIR / "models" / "delay_model.joblib"))
)
META_PATH = Path(
    os.getenv("DELAY_MODEL_META_PATH", str(ROOT_DIR / "models" / "delay_model_meta.json"))
)

_MODEL: Any = None
_META: dict[str, Any] | None = None

DEFAULT_FEATURE_COLUMNS = [
    "station_seq",
    "lag_delay_1",
    "lag_delay_2",
    "lag_delay_3",
    "delta_delay_1",
    "roll_mean_delay_3",
    "lag_is_actual_1",
    "is_actual",
]

CITY_ALIASES: dict[str, str] = {
    "KALABURAGI": "KLBG",
    "GULBARGA": "KLBG",
    "HYDERABAD": "HYB",
    "SECUNDERABAD": "SC",
    "BENGALURU": "SMVB",
    "BANGALORE": "BNC",
    "KOLHAPUR": "KOP",
    "HUBBALLI": "UBL",
    "HUBLI": "UBL",
    "MUMBAI": "CSMT",
    "PUNE": "PUNE",
    "SOLAPUR": "SUR",
    "VIJAYAPURA": "BJP",
    "BIJAPUR": "BJP",
    "VISAKHAPATNAM": "VSKP",
    "BHUBANESWAR": "BBSN",
}


def _normalize_station(place: str) -> str:
  cleaned = (place or "").strip().upper()
  return CITY_ALIASES.get(cleaned, cleaned)


def load_routes(routes_path: Path = ROUTES_PATH) -> dict[str, dict[str, Any]]:
  if not routes_path.exists():
    return {}
  data = json.loads(routes_path.read_text(encoding="utf-8"))
  return data if isinstance(data, dict) else {}


def _railcore_headers() -> dict[str, str]:
  api_key = os.getenv("RAILCORE_KEY")
  if not api_key:
    raise ValueError("RAILCORE_KEY is not set in the environment or .env file.")
  return {"Authorization": f"Bearer {api_key}"}


def _format_station_ref(value: object) -> str:
  if isinstance(value, dict):
    code = value.get("station_code") or value.get("code") or ""
    name = value.get("station_name") or value.get("name") or ""
    if code and name:
      return f"{code} ({name})"
    return code or name or ""
  return str(value).strip() if value else ""


def _load_delay_model() -> tuple[Any, dict[str, Any]]:
  global _MODEL, _META
  if _MODEL is None:
    if not MODEL_PATH.exists():
      raise FileNotFoundError(f"Model artifact not found at {MODEL_PATH}")
    _MODEL = joblib.load(MODEL_PATH)
  if _META is None:
    if META_PATH.exists():
      parsed = json.loads(META_PATH.read_text(encoding="utf-8"))
      _META = parsed if isinstance(parsed, dict) else {}
    else:
      _META = {}
  return _MODEL, _META


class PredictDelayInput(BaseModel):
  train_no: str = Field(..., min_length=1, description="Indian Railways train number")
  run_date: Optional[str] = Field(
      default=None, description="Optional journey date in YYYY-MM-DD format"
  )
  station_seq: Optional[int] = Field(
      default=None, description="Optional target/current station sequence override"
  )


class ScheduleSnapshotInput(BaseModel):
  train_no: str = Field(..., min_length=1, description="Indian Railways train number")
  station_code: str = Field(..., min_length=1, description="Station code or city alias (e.g. HYB, KLBG)")
  limit: int = Field(default=3, ge=1, le=10, description="Number of recent snapshots to return")


@tool
def get_live_status(
    train_no: str,
    from_station: Optional[str] = None,
    to_station: Optional[str] = None,
) -> str:
  """Fetch live running status and latest station delay info for a train from RailCore."""
  url = f"{RAILCORE_BASE_URL.rstrip('/')}/v1/trains/{train_no.strip()}/live"
  params: dict[str, str] = {}
  if from_station:
    params["from"] = _normalize_station(from_station)
  if to_station:
    params["to"] = _normalize_station(to_station)

  try:
    resp = requests.get(
        url, headers=_railcore_headers(), params=params, timeout=15
    )
    if resp.status_code != 200:
      return (
          f"RailCore error {resp.status_code} for train {train_no}:"
          f" {resp.text[:300]}"
      )
    payload = resp.json()
  except requests.ConnectionError:
    return (
        f"Live feed unreachable for train {train_no} (DNS/network error to"
        f" {RAILCORE_BASE_URL}). Historical SQLite analytics remain available."
    )
  except requests.RequestException as exc:
    return f"Network error querying live status for train {train_no}: {exc}"

  data = payload.get("data", payload) if isinstance(payload, dict) else {}
  if not isinstance(data, dict):
    data = {}

  train_name = data.get("train_name") or data.get("name") or "Unknown Train"
  journey_date = data.get("journey_date") or data.get("start_date") or "N/A"
  current_loc = (
      _format_station_ref(data.get("current_station"))
      or _format_station_ref(data.get("current_location"))
      or _format_station_ref(data.get("position"))
      or _format_station_ref(data.get("last_station"))
  )
  status_msg = (
      data.get("status_message")
      or data.get("current_status")
      or data.get("status")
      or "No summary message"
  )
  stations = data.get("stations") or data.get("route") or []
  if not isinstance(stations, list):
    stations = []

  delayed_stations = []
  last_reached = ""
  for st in stations:
    if not isinstance(st, dict):
      continue
    code = st.get("station_code") or st.get("code") or "?"
    name = st.get("station_name") or st.get("name") or ""
    if (
        st.get("actual_arrival")
        or st.get("actual_departure")
        or st.get("departed")
    ):
      last_reached = f"{code} ({name})".strip()
    delay = st.get("delay_minutes")
    if delay is None:
      delay = st.get("arrival_delay") or st.get("delay")
    if isinstance(delay, (int, float)) and delay > 0:
      delayed_stations.append(f"{code} ({name}): +{int(delay)}m")

  location_display = current_loc or last_reached or "Not reported in feed"
  lines = [
      f"Train {train_no} — {train_name} | Journey Date: {journey_date}",
      f"Current Location: {location_display}",
      f"Status: {status_msg}",
      (
          f"Stations in feed: {len(stations)} | Delayed stops:"
          f" {len(delayed_stations)}"
      ),
  ]
  if delayed_stations:
    lines.append("Sample delays: " + ", ".join(delayed_stations[:8]))
  return "\n".join(lines)


@tool
def get_delay_analytics(
    train_no: Optional[str] = None,
    run_date: Optional[str] = None,
) -> str:
  """Query historical delay statistics from SQLite (train_delays table), optionally filtered by train_no or run_date (YYYY-MM-DD)."""
  clauses = ["delay_minutes IS NOT NULL"]
  params: list[object] = []

  if train_no:
    clauses.append("CAST(train_no AS TEXT) = ?")
    params.append(train_no.strip())
  if run_date:
    clauses.append("run_date = ?")
    params.append(run_date.strip())

  where_sql = " AND ".join(clauses)
  sql = f"""
    SELECT
        COUNT(*) AS total_records,
        COUNT(DISTINCT CAST(train_no AS TEXT)) AS train_count,
        COUNT(DISTINCT run_date) AS date_count,
        ROUND(AVG(delay_minutes), 1) AS avg_delay,
        MAX(delay_minutes) AS max_delay,
        SUM(CASE WHEN delay_minutes <= 0 THEN 1 ELSE 0 END) AS on_time_or_early,
        SUM(CASE WHEN delay_minutes > 0 AND delay_minutes <= 15 THEN 1 ELSE 0 END) AS minor_delay,
        SUM(CASE WHEN delay_minutes > 15 THEN 1 ELSE 0 END) AS major_delay
    FROM train_delays
    WHERE {where_sql};
    """

  with get_connection(DEFAULT_DB_PATH) as conn:
    row = conn.execute(sql, params).fetchone()

  if not row or row["total_records"] == 0:
    return "No historical delay records found matching those filters."

  return (
      f"Historical Delay Summary (trains={row['train_count']},"
      f" dates={row['date_count']}):\n"
      f"- Total station observations: {row['total_records']}\n"
      f"- Average delay: {row['avg_delay']} min | Max delay: {row['max_delay']}"
      " min\n"
      f"- On-time/early (<=0m): {row['on_time_or_early']} | Minor (1-15m):"
      f" {row['minor_delay']} | Major (>15m): {row['major_delay']}"
  )


@tool
def get_station_bottlenecks(
    train_no: Optional[str] = None,
    limit: int = 10,
) -> str:
  """Rank stations with the highest average arrival delay from historical SQLite records."""
  clauses = ["delay_minutes IS NOT NULL"]
  params: list[object] = []

  if train_no:
    clauses.append("CAST(train_no AS TEXT) = ?")
    params.append(train_no.strip())

  params.append(max(1, min(int(limit), 50)))
  where_sql = " AND ".join(clauses)

  sql = f"""
    SELECT
        station_code,
        MAX(station_name) AS station_name,
        COUNT(*) AS observations,
        ROUND(AVG(delay_minutes), 1) AS avg_delay,
        MAX(delay_minutes) AS max_delay
    FROM train_delays
    WHERE {where_sql}
    GROUP BY station_code
    HAVING COUNT(*) >= 1 AND AVG(delay_minutes) > 0
    ORDER BY avg_delay DESC, observations DESC
    LIMIT ?;
    """

  with get_connection(DEFAULT_DB_PATH) as conn:
    rows = conn.execute(sql, params).fetchall()

  if not rows:
    return "No delayed stations found in the database for the given filter."

  header = (
      f"Top Delayed Stations (train={train_no or 'ALL'}):"
      if train_no
      else "Top Delayed Stations (All Tracked Trains):"
  )
  formatted = [
      f"{idx}. {r['station_code']} ({r['station_name']}) — avg"
      f" +{r['avg_delay']}m, max +{r['max_delay']}m across"
      f" {r['observations']} stops"
      for idx, r in enumerate(rows, start=1)
  ]
  return header + "\n" + "\n".join(formatted)


@tool
def find_trains_between(origin: str, destination: str) -> dict[str, Any]:
  """Find tracked trains operating from origin to destination in stop order, with SQLite delay stats."""
  orig = _normalize_station(origin)
  dest = _normalize_station(destination)
  routes = load_routes()

  matches: list[dict[str, Any]] = []
  edge_cases: list[dict[str, Any]] = []

  for train_no, info in routes.items():
    if not isinstance(info, dict):
      continue
    stops = [str(s).upper() for s in (info.get("stops") or [])]
    if orig in stops and dest in stops and stops.index(orig) < stops.index(dest):
      entry = {
          "train_no": str(train_no),
          "name": info.get("name", f"Train {train_no}"),
          "corridor": info.get("corridor", ""),
          "origin_matched": orig,
          "destination_matched": dest,
          "stops": stops,
          "requires_from_to": bool(info.get("requires_from_to", False)),
      }
      if entry["requires_from_to"]:
        edge_cases.append(entry)
      else:
        matches.append(entry)

  all_matched_nos = [m["train_no"] for m in matches + edge_cases]
  stats_by_train: dict[str, dict[str, Any]] = {}

  if all_matched_nos:
    placeholders = ",".join("?" for _ in all_matched_nos)
    sql = f"""
        SELECT
            CAST(train_no AS TEXT) AS train_no,
            COUNT(*) AS obs_count,
            ROUND(AVG(delay_minutes), 1) AS avg_delay_min,
            MAX(delay_minutes) AS max_delay_min,
            MAX(run_date) AS latest_run_date,
            MAX(ingested_at) AS latest_ingested_at
        FROM train_delays
        WHERE CAST(train_no AS TEXT) IN ({placeholders})
          AND delay_minutes IS NOT NULL
        GROUP BY CAST(train_no AS TEXT)
        """
    with get_connection(DEFAULT_DB_PATH) as conn:
      for row in conn.execute(sql, all_matched_nos):
        stats_by_train[str(row["train_no"])] = dict(row)

  for item in matches + edge_cases:
    item["db_stats"] = stats_by_train.get(
        item["train_no"],
        {
            "obs_count": 0,
            "avg_delay_min": None,
            "max_delay_min": None,
            "latest_run_date": None,
            "latest_ingested_at": None,
        },
    )

  return {
      "origin": orig,
      "destination": dest,
      "routes_file_found": ROUTES_PATH.exists(),
      "matches": matches,
      "requires_explicit_from_to": edge_cases,
  }


@tool("get_station_schedule_snapshot", args_schema=ScheduleSnapshotInput)
def get_station_schedule_snapshot(
    train_no: str,
    station_code: str,
    limit: int = 3,
) -> str:
  """Fetch recent recorded scheduled_arrival, actual_arrival, delay, and freshness for a train at a specific station from SQLite."""
  try:
    train_key = str(train_no).strip()
    station_key = _normalize_station(station_code)
    capped_limit = max(1, min(int(limit), 10))

    with get_connection(DEFAULT_DB_PATH) as conn:
      conn.row_factory = sqlite3.Row
      rows = conn.execute(
          """
          SELECT
              run_date,
              station_code,
              station_name,
              scheduled_arrival,
              actual_arrival,
              delay_minutes,
              is_actual,
              ingested_at
          FROM train_delays
          WHERE CAST(train_no AS TEXT) = ?
            AND UPPER(station_code) = ?
          ORDER BY run_date DESC, id DESC
          LIMIT ?
          """,
          (train_key, station_key, capped_limit),
      ).fetchall()

    if not rows:
      return (
          f"No SQLite schedule snapshot rows for train {train_key} at"
          f" {station_key} (static timetable is not stored in"
          " train_routes.json)."
      )

    lines = [
        f"Recent SQLite snapshots for train {train_key} at {station_key}:"
    ]
    for r in rows:
      kind = "actual" if int(r["is_actual"] or 0) == 1 else "ETA/snapshot"
      lines.append(
          f"- run_date={r['run_date']} | sched={r['scheduled_arrival'] or 'N/A'}"
          f" | arr={r['actual_arrival'] or 'N/A'} | delay={r['delay_minutes']}m"
          f" ({kind}) | ingested_at={r['ingested_at'] or 'unknown'}"
      )
    return "\n".join(lines)
  except Exception as exc:
    return (
        f"Schedule snapshot unavailable for train {train_no} at"
        f" {station_code}: {exc}"
    )


@tool("predict_arrival_delay", args_schema=PredictDelayInput)
def predict_arrival_delay(
    train_no: str,
    run_date: Optional[str] = None,
    station_seq: Optional[int] = None,
) -> str:
  """Predict next-stop arrival delay (minutes) from SQLite history using the trained HGBR baseline."""
  try:
    train_key = str(train_no).strip()
    model, meta = _load_delay_model()
    raw_cols = meta.get("feature_columns")
    feature_cols = (
        [str(c) for c in raw_cols]
        if isinstance(raw_cols, list) and raw_cols
        else DEFAULT_FEATURE_COLUMNS
    )

    with get_connection(DEFAULT_DB_PATH) as conn:
      conn.row_factory = sqlite3.Row
      if run_date:
        cur = conn.execute(
            """
            SELECT run_date, station_code, station_seq, delay_minutes, is_actual, ingested_at
            FROM train_delays
            WHERE CAST(train_no AS TEXT) = ? AND run_date = ?
            ORDER BY station_seq DESC, id DESC
            LIMIT 4
            """,
            (train_key, run_date.strip()),
        )
      else:
        cur = conn.execute(
            """
            SELECT run_date, station_code, station_seq, delay_minutes, is_actual, ingested_at
            FROM train_delays
            WHERE CAST(train_no AS TEXT) = ?
            ORDER BY run_date DESC, station_seq DESC, id DESC
            LIMIT 4
            """,
            (train_key,),
        )
      rows = [dict(r) for r in cur.fetchall()]

    if not rows:
      return (
          f"No SQLite snapshot rows found for train {train_key}; cannot run"
          " delay forecast."
      )

    delays = [
        float(r["delay_minutes"])
        for r in rows
        if r["delay_minutes"] is not None
    ]
    actuals = [int(r["is_actual"] or 0) for r in rows]
    if not delays:
      return (
          f"Stored rows for train {train_key} have no numeric delay values."
      )

    lag_1 = delays[0]
    lag_2 = delays[1] if len(delays) > 1 else None
    lag_3 = delays[2] if len(delays) > 2 else None
    delta_1 = (lag_1 - lag_2) if lag_2 is not None else None
    roll_3 = sum(delays[:3]) / min(len(delays), 3)
    seq = (
        int(station_seq)
        if station_seq is not None
        else int(rows[0]["station_seq"] or 0)
    )
    is_act = actuals[0] if actuals else 0
    lag_is_act_1 = actuals[1] if len(actuals) > 1 else 0

    feature_row = {
        "station_seq": seq,
        "lag_delay_1": lag_1,
        "lag_delay_2": lag_2,
        "lag_delay_3": lag_3,
        "delta_delay_1": delta_1,
        "roll_mean_delay_3": roll_3,
        "lag_is_actual_1": lag_is_act_1,
        "is_actual": is_act,
    }
    frame = pd.DataFrame([feature_row])[feature_cols]

    pred_min = float(model.predict(frame)[0])
    latest_run_date = rows[0]["run_date"]
    latest_station = rows[0]["station_code"]
    latest_ingested = rows[0]["ingested_at"] or "unknown"
    risk_note = "high (>15m)" if pred_min > 15 else "moderate/low (<=15m)"

    return (
        f"Train {train_key} forecast from SQLite (run_date={latest_run_date},"
        f" latest stop {latest_station}, seq {seq}, ingested_at={latest_ingested}):"
        f" predicted next-stop delay ~{pred_min:.1f} min ({risk_note};"
        f" provisional ETA-assisted HGBR baseline, current lag_1={lag_1:.0f} min)."
    )
  except Exception as exc:
    return f"Forecast unavailable for train {train_no}: {exc}"