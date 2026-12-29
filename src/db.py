from datetime import datetime, timezone
import os
from pathlib import Path
import sqlite3
from typing import Iterable, Sequence

DEFAULT_DB_PATH = Path(os.getenv("DB_PATH", "data/train_delays.db"))

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS train_delays (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    train_no TEXT NOT NULL,
    run_date TEXT NOT NULL,
    station_seq INTEGER NOT NULL DEFAULT 0,
    station_code TEXT NOT NULL,
    station_name TEXT NOT NULL,
    scheduled_arrival TEXT,
    actual_arrival TEXT,
    delay_minutes INTEGER,
    is_actual INTEGER NOT NULL DEFAULT 0,
    distance_km REAL,
    source TEXT NOT NULL DEFAULT 'live',
    ingested_at TEXT NOT NULL,
    UNIQUE(train_no, run_date, station_code, station_seq)
);
"""


def _existing_columns(conn: sqlite3.Connection, table: str) -> set[str]:
  rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
  return {row["name"] for row in rows}


def _migrate_schema(conn: sqlite3.Connection) -> None:
  table_exists = conn.execute(
      "SELECT 1 FROM sqlite_master WHERE type='table' AND name='train_delays'"
  ).fetchone()

  if not table_exists:
    conn.executescript(SCHEMA_SQL)
    return

  cols = _existing_columns(conn, "train_delays")
  migrations = {
      "station_seq": (
          "ALTER TABLE train_delays ADD COLUMN station_seq INTEGER NOT NULL"
          " DEFAULT 0"
      ),
      "is_actual": (
          "ALTER TABLE train_delays ADD COLUMN is_actual INTEGER NOT NULL"
          " DEFAULT 0"
      ),
      "distance_km": "ALTER TABLE train_delays ADD COLUMN distance_km REAL",
      "ingested_at": "ALTER TABLE train_delays ADD COLUMN ingested_at TEXT",
  }
  for col, ddl in migrations.items():
    if col not in cols:
      conn.execute(ddl)

  # Backfill station_seq from existing id order per run so lag features keep stop order.
  conn.execute("""
      WITH ranked AS (
          SELECT id,
                 ROW_NUMBER() OVER (
                     PARTITION BY train_no, run_date
                     ORDER BY id ASC
                 ) - 1 AS seq
          FROM train_delays
      )
      UPDATE train_delays
      SET station_seq = (
          SELECT seq FROM ranked WHERE ranked.id = train_delays.id
      )
      WHERE station_seq = 0
      """)

  conn.execute("""
      CREATE UNIQUE INDEX IF NOT EXISTS uq_train_delays_run_station
          ON train_delays (train_no, run_date, station_code, station_seq)
      """)
  conn.execute("""
      CREATE INDEX IF NOT EXISTS idx_train_delays_run
          ON train_delays (train_no, run_date, station_seq)
      """)


def get_connection(db_path: Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
  resolved_path = Path(db_path)
  resolved_path.parent.mkdir(parents=True, exist_ok=True)
  conn = sqlite3.connect(resolved_path)
  conn.row_factory = sqlite3.Row
  _migrate_schema(conn)
  conn.commit()
  return conn


def save_delay_rows(
    rows: Iterable[Sequence], db_path: Path = DEFAULT_DB_PATH
) -> int:
  now_iso = datetime.now(timezone.utc).isoformat()
  prepared: list[tuple] = []

  for r in rows:
    if len(r) == 8:
      (
          train_no,
          run_date,
          station_code,
          station_name,
          scheduled_arrival,
          actual_arrival,
          delay_minutes,
          source,
      ) = r
      prepared.append((
          str(train_no),
          str(run_date),
          0,
          str(station_code),
          str(station_name),
          scheduled_arrival,
          actual_arrival,
          delay_minutes,
          0,
          None,
          str(source),
          now_iso,
      ))
    elif len(r) == 11:
      (
          train_no,
          run_date,
          station_seq,
          station_code,
          station_name,
          scheduled_arrival,
          actual_arrival,
          delay_minutes,
          is_actual,
          distance_km,
          source,
      ) = r
      prepared.append((
          str(train_no),
          str(run_date),
          int(station_seq),
          str(station_code),
          str(station_name),
          scheduled_arrival,
          actual_arrival,
          delay_minutes,
          int(bool(is_actual)),
          distance_km,
          str(source),
          now_iso,
      ))
    else:
      raise ValueError(f"Expected 8- or 11-item row tuple, got {len(r)}")

  if not prepared:
    return 0

  sql = """
    INSERT OR IGNORE INTO train_delays (
        train_no, run_date, station_seq, station_code, station_name,
        scheduled_arrival, actual_arrival, delay_minutes, is_actual,
        distance_km, source, ingested_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
    """
  with get_connection(db_path) as conn:
    cursor = conn.cursor()
    cursor.executemany(sql, prepared)
    conn.commit()
    return cursor.rowcount