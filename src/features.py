from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .db import DEFAULT_DB_PATH, get_connection

FEATURE_COLUMNS: list[str] = [
    "station_seq",
    "lag_delay_1",
    "lag_delay_2",
    "lag_delay_3",
    "delta_delay_1",
    "delta_delay_2",
    "roll_mean_delay_3",
    "roll_max_delay_3",
    "lag_is_actual_1",
    "cum_actual_stops_prior",
    "delta_distance_km",
]


def load_delay_dataframe(db_path: Path = DEFAULT_DB_PATH) -> pd.DataFrame:
  query = """
        SELECT
            id,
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
            ingested_at
        FROM train_delays
        ORDER BY train_no, run_date, station_seq, id
    """
  with get_connection(db_path) as conn:
    return pd.read_sql_query(query, conn)


def build_causal_features(
    df: pd.DataFrame,
    *,
    actual_only_targets: bool = True,
    target_mode: str = "next_stop",  # "next_stop" or "destination"
) -> pd.DataFrame:
  if df.empty:
    return df.copy()

  work = df.copy()
  work["train_no"] = work["train_no"].astype(str)
  work["run_date"] = work["run_date"].astype(str)
  work["station_seq"] = (
      pd.to_numeric(work["station_seq"], errors="coerce").fillna(0).astype(int)
  )
  work["delay_num"] = pd.to_numeric(work["delay_minutes"], errors="coerce")
  work["is_actual"] = (
      pd.to_numeric(work["is_actual"], errors="coerce").fillna(0).astype(int)
  )
  work["distance_km"] = pd.to_numeric(work["distance_km"], errors="coerce")

  work = work.sort_values(
      ["train_no", "run_date", "station_seq", "id"]
  ).reset_index(drop=True)
  group_cols = ["train_no", "run_date"]

  # Strictly causal lag features (shifted so current/future delays never leak)
  work["lag_delay_1"] = work.groupby(group_cols)["delay_num"].shift(1)
  work["lag_delay_2"] = work.groupby(group_cols)["delay_num"].shift(2)
  work["lag_delay_3"] = work.groupby(group_cols)["delay_num"].shift(3)

  work["delta_delay_1"] = work["lag_delay_1"] - work["lag_delay_2"]
  work["delta_delay_2"] = work["lag_delay_2"] - work["lag_delay_3"]

  work["roll_mean_delay_3"] = work.groupby(group_cols)["delay_num"].transform(
      lambda s: s.shift(1).rolling(3, min_periods=1).mean()
  )
  work["roll_max_delay_3"] = work.groupby(group_cols)["delay_num"].transform(
      lambda s: s.shift(1).rolling(3, min_periods=1).max()
  )

  # Observation history (actual vs ETA)
  work["lag_is_actual_1"] = (
      work.groupby(group_cols)["is_actual"].shift(1).fillna(0).astype(int)
  )
  work["cum_actual_stops_prior"] = (
      work.groupby(group_cols)["is_actual"].cumsum() - work["is_actual"]
  )

  # Optional distance delta (stays NaN safely when distance_km is NULL)
  prev_dist = work.groupby(group_cols)["distance_km"].shift(1)
  work["delta_distance_km"] = work["distance_km"] - prev_dist

  # Target construction
  target_candidates = (
      work["delay_num"].where(work["is_actual"] == 1)
      if actual_only_targets
      else work["delay_num"]
  )

  if target_mode == "next_stop":
    work["target_delay"] = target_candidates.groupby(
        [work["train_no"], work["run_date"]]
    ).shift(-1)
  elif target_mode == "destination":
    dest_df = (
        work.assign(_target_candidate=target_candidates)
        .dropna(subset=["_target_candidate"])
        .groupby(group_cols, as_index=False)["_target_candidate"]
        .last()
        .rename(columns={"_target_candidate": "target_delay"})
    )
    work = work.merge(dest_df, on=group_cols, how="left")
  else:
    raise ValueError(
        f"Unsupported target_mode={target_mode!r}. Use 'next_stop' or"
        " 'destination'."
    )

  return work


def time_group_split(
    features_df: pd.DataFrame,
    val_ratio: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
  if features_df.empty:
    return features_df.copy(), features_df.copy()

  dates = sorted(features_df["run_date"].dropna().astype(str).unique())
  if len(dates) < 2:
    return features_df.copy(), features_df.iloc[0:0].copy()

  split_idx = max(1, min(len(dates) - 1, int(len(dates) * (1.0 - val_ratio))))
  train_dates = set(dates[:split_idx])
  val_dates = set(dates[split_idx:])

  train_df = features_df[features_df["run_date"].isin(train_dates)].copy()
  val_df = features_df[features_df["run_date"].isin(val_dates)].copy()
  return train_df, val_df


def main() -> None:
  parser = argparse.ArgumentParser(
      description="Build leak-free delay features."
  )
  parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
  parser.add_argument(
      "--target-mode",
      choices=["next_stop", "destination"],
      default="next_stop",
  )
  parser.add_argument(
      "--include-eta-targets",
      action="store_true",
      help="Allow rows with is_actual=0 to serve as targets (not recommended).",
  )
  args = parser.parse_args()

  raw_df = load_delay_dataframe(args.db)
  feat_df = build_causal_features(
      raw_df,
      actual_only_targets=not args.include_eta_targets,
      target_mode=args.target_mode,
  )
  train_df, val_df = time_group_split(feat_df)

  print(f"Raw rows:          {len(raw_df)}")
  print(f"Feature rows:      {len(feat_df)}")
  print(f"Labeled targets:   {int(feat_df['target_delay'].notna().sum())}")
  print(f"Non-null lag_1:    {int(feat_df['lag_delay_1'].notna().sum())}")
  print(
      f"Train / Val dates: {train_df['run_date'].nunique()} /"
      f" {val_df['run_date'].nunique()}"
  )
  print(f"Train / Val rows:  {len(train_df)} / {len(val_df)}")


if __name__ == "__main__":
  main()