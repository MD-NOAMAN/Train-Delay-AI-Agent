# src/train_baseline.py
from pathlib import Path
import json
import sqlite3
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

DB_PATH = Path("data/train_delays.db")
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "delay_model.joblib"
META_PATH = MODEL_DIR / "delay_model_meta.json"

FEATURE_COLUMNS = [
    "station_seq",
    "lag_delay_1",
    "lag_delay_2",
    "lag_delay_3",
    "delta_delay_1",
    "roll_mean_delay_3",
    "lag_is_actual_1",
    "is_actual",
]


def load_data(db_path: Path = DB_PATH) -> pd.DataFrame:
    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql_query(
            """
            SELECT id, train_no, run_date, station_code, station_seq,
                   delay_minutes, is_actual, distance_km, ingested_at
            FROM train_delays
            """,
            conn,
        )
    df["train_no"] = df["train_no"].astype(str)
    df["run_date"] = df["run_date"].astype(str)
    df["station_seq"] = pd.to_numeric(df["station_seq"], errors="coerce").fillna(0).astype(int)
    df["delay_num"] = pd.to_numeric(df["delay_minutes"], errors="coerce")
    df["is_actual"] = pd.to_numeric(df["is_actual"], errors="coerce").fillna(0).astype(int)
    return df.dropna(subset=["delay_num"]).sort_values(
        ["train_no", "run_date", "station_seq", "id"]
    ).reset_index(drop=True)


def build_features(df: pd.DataFrame, actual_only_targets: bool = False) -> pd.DataFrame:
    g = df.groupby(["train_no", "run_date"], sort=False)
    out = df.copy()

    # Causal lags (strictly past stops)
    out["lag_delay_1"] = g["delay_num"].shift(1)
    out["lag_delay_2"] = g["delay_num"].shift(2)
    out["lag_delay_3"] = g["delay_num"].shift(3)
    out["delta_delay_1"] = out["lag_delay_1"] - out["lag_delay_2"]
    out["roll_mean_delay_3"] = g["delay_num"].transform(
        lambda s: s.shift(1).rolling(3, min_periods=1).mean()
    )
    out["lag_is_actual_1"] = g["is_actual"].shift(1).fillna(0).astype(int)

    # Next-stop target
    if actual_only_targets:
        masked = out["delay_num"].where(out["is_actual"] == 1)
        out["target"] = masked.groupby([out["train_no"], out["run_date"]]).shift(-1)
    else:
        out["target"] = g["delay_num"].shift(-1)

    return out


def time_group_split(df: pd.DataFrame, val_ratio: float = 0.2):
    dates = sorted(df["run_date"].unique())
    split_idx = max(1, min(len(dates) - 1, int(len(dates) * (1 - val_ratio))))
    train_dates = set(dates[:split_idx])
    val_dates = set(dates[split_idx:])
    return (
        df[df["run_date"].isin(train_dates)].copy(),
        df[df["run_date"].isin(val_dates)].copy(),
        sorted(train_dates),
        sorted(val_dates),
    )


def eval_metrics(y_true, y_pred) -> dict:
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 3),
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 3),
    }


def main():
    raw = load_data()
    feat = build_features(raw, actual_only_targets=False)
    train_df, val_df, train_dates, val_dates = time_group_split(feat, val_ratio=0.2)

    tr = train_df.dropna(subset=["target", "lag_delay_1"])
    va = val_df.dropna(subset=["target", "lag_delay_1"])
    va_act = va[va["is_actual"] == 1]

    # 1. Baselines
    persistence_va = eval_metrics(va["target"], va["lag_delay_1"])
    station_mean_map = tr.groupby("station_code")["target"].mean()
    global_mean = float(tr["target"].mean())
    st_mean_pred = va["station_code"].map(station_mean_map).fillna(global_mean)
    station_mean_va = eval_metrics(va["target"], st_mean_pred)

    # 2. Ridge regression (simple linear baseline)
    ridge = Ridge(alpha=1.0)
    ridge_tr = tr[FEATURE_COLUMNS].fillna(0.0)
    ridge_va = va[FEATURE_COLUMNS].fillna(0.0)
    ridge.fit(ridge_tr, tr["target"])
    ridge_metrics = eval_metrics(va["target"], ridge.predict(ridge_va))

    # 3. HistGradientBoostingRegressor (handles NaNs natively)
    hgbr = HistGradientBoostingRegressor(
        max_iter=150,
        learning_rate=0.05,
        max_depth=6,
        random_state=42,
    )
    hgbr.fit(tr[FEATURE_COLUMNS], tr["target"])
    hgbr_preds = hgbr.predict(va[FEATURE_COLUMNS])
    hgbr_metrics = eval_metrics(va["target"], hgbr_preds)

    # Diagnostic slice on actual-flagged rows
    actual_slice_metrics = (
        eval_metrics(va_act["target"], hgbr.predict(va_act[FEATURE_COLUMNS]))
        if len(va_act) > 0
        else None
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(hgbr, MODEL_PATH)

    meta = {
        "model_type": "HistGradientBoostingRegressor",
        "target": "next_stop_delay_minutes (ETA-assisted provisional)",
        "feature_columns": FEATURE_COLUMNS,
        "train_rows": int(len(tr)),
        "val_rows": int(len(va)),
        "train_dates": train_dates,
        "val_dates": val_dates,
        "metrics": {
            "persistence_lag1": persistence_va,
            "station_mean": station_mean_va,
            "ridge": ridge_metrics,
            "hgbr": hgbr_metrics,
            "hgbr_val_is_actual_1": {
                "n": int(len(va_act)),
                **(actual_slice_metrics or {}),
            },
        },
    }
    META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"Saved model -> {MODEL_PATH}")
    print(f"Saved meta  -> {META_PATH}")
    print(json.dumps(meta["metrics"], indent=2))


if __name__ == "__main__":
    main()