# Train Delay AI Agent

An end-to-end Indian Railways delay analytics, live status, and next-stop delay prediction assistant built around trains departing **Kalaburagi (KLBG)** using the **RailCore API**, **SQLite**, **scikit-learn (`HistGradientBoostingRegressor`)**, **LangChain + Gemini**, and **Streamlit**.

## Features
- **Live Status Lookup (RailCore):** Real-time train status with station alias normalization (e.g., `kalaburagi` -> `KLBG`, `hyderabad` -> `HYB`, `bangalore` -> `SBC`) and 1-6 character code validation before calling the API.
- **Historical SQLite Analytics:** Inspect stored station-level observations, delay distributions, averages, maxima, and recurring bottleneck stations across tracked runs.
- **Route & Schedule Lookup:** Find tracked trains between stations and pull recorded station schedule snapshots from SQLite (`train_routes.json` + `train_delays.db`).
- **Provisional Delay Prediction (HGBR):** Predict arrival delay using causal lag features (`shift(1..3)`, deltas, rolling statistics) and time-group validation splits by `run_date`.
- **Tool-Calling AI Agent:** Messenger-style dark-mode Streamlit chat UI powered by LangChain & Gemini, displaying `tools_used` badges on every response and graceful fallbacks when the live feed is unreachable.

## Current Dataset Snapshot
| Metric | Value |
| --- | --- |
| Scope | Trains from Kalaburagi (`KLBG`) |
| Stored Rows | 18,924 |
| Tracked Trains | 9 |
| Run Dates | 21 |
| Avg / Max Delay | 23.7m / 170m |

> **Known Data Note:** Train **57155** (Kalaburagi-Hyderabad Passenger) currently has `0` ingested observations in `data/train_delays.db`. Additional `KLBG` corridor runs and model retraining are planned for the next ingestion cycle.

## Project Structure
- `app.py` — Streamlit chat UI, sidebar live check & station guard
- `requirements.txt` — Minimal deployment dependencies
- `data/train_delays.db` — SQLite observation history
- `data/train_routes.json` — Configured RailCore routes
- `models/delay_model.joblib` — Provisional HGBR delay baseline
- `models/delay_model_meta.json` — Model metadata
- `src/agent.py` — LangChain + Gemini tool-calling agent
- `src/db.py` — SQLite connection helper
- `src/features.py` — Causal lag & rolling feature engineering
- `src/ingester.py` — RailCore API ingestion pipeline
- `src/tools.py` — Agent tools (`get_live_status`, `get_delay_analytics`, `get_station_bottlenecks`, `get_station_schedule_snapshot`, `find_trains_between`, `predict_arrival_delay`)
- `src/train_baseline.py` — HGBR baseline training script

## Quick Start (Local)
1. Clone and create a virtual environment:
   ```bash
   git clone [https://github.com/MD-NOAMAN/Train-Delay-AI-Agent.git](https://github.com/MD-NOAMAN/Train-Delay-AI-Agent.git)
   cd Train-Delay-AI-Agent
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Add a `.env` file in the project root (do not commit):
   ```env
   GEMINI_API_KEY=your_gemini_api_key
   RAILCORE_API_KEY=your_railcore_api_key
   ```
4. Run the app:
   ```bash
   streamlit run app.py
   ```

## Model Status & Limitations
The bundled `models/delay_model.joblib` is a **provisional ETA-assisted HGBR baseline** for demo and portfolio use, not production passenger SLAs. Planned updates include expanded `KLBG` corridor ingestion, MLflow baseline logging (`persistence_lag1`, `station_mean`, `ridge`, `hgbr`, and `is_actual == 1` slices), and a dedicated `MODEL_CARD.md`.
