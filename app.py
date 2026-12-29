import re
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
import streamlit as st

from src.agent import ask_agent
from src.db import DEFAULT_DB_PATH, get_connection
from src.tools import get_live_status

load_dotenv()

TOOL_LABELS: dict[str, str] = {
    "get_live_status": "Live Status (RailCore)",
    "get_delay_analytics": "Historical SQLite Stats",
    "get_station_bottlenecks": "SQLite Bottlenecks",
    "get_station_schedule_snapshot": "Schedule Snapshot (SQLite)",
    "find_trains_between": "Route Finder (train_routes.json + SQLite)",
    "predict_arrival_delay": "Delay Predictor (HGBR)",
}

STATION_ALIASES: dict[str, str] = {
    "KALABURAGI": "KLBG",
    "GULBARGA": "KLBG",
    "HYDERABAD": "HYB",
    "SECUNDERABAD": "SC",
    "BENGALURU": "SBC",
    "BANGLORE": "SBC",
    "BANGALORE": "SBC",
    "HUBBALLI": "UBL",
    "HUBLI": "UBL",
    "MUMBAI": "CSMT",
    "PUNE": "PUNE",
}

STATION_CODE_RE = re.compile(r"^[A-Z0-9]{1,6}$")

st.set_page_config(
    page_title="Train Delay AI Agent",
    page_icon="🚆",
    layout="wide",
)

UI = """
<style>
.stApp {background:radial-gradient(800px 450px at 80% 0%,#3b1d6e66,transparent),#070b1c;}
[data-testid="stHeader"] {background:transparent;}
.block-container {max-width:860px; padding-top:3.5rem;}
.bot {display:flex; align-items:center; gap:14px; padding:14px 18px; margin-bottom:14px; border-radius:20px; background:linear-gradient(90deg,#4c1d95,#9d2466); box-shadow:0 10px 30px #7c3aed44;}
.icon {display:grid; place-items:center; width:48px; height:48px; border-radius:50%; background:#fff; font-size:26px; flex-shrink:0;}
.bot b {display:block; color:#fff; font-size:1.35rem;}
.bot small {color:#eadcff; font-size:.9rem;}
[data-testid="stMetric"] {background:#111836; border:1px solid #7c8cff33; border-radius:14px; padding:8px 14px; margin-bottom:14px;}
[data-testid="stMetricValue"] {font-size:1.15rem; color:#ffd166;}
[data-testid="stMetricLabel"] p {color:#aab6ee; font-size:.78rem;}
[data-testid="stSidebar"] {background:#0e1230; border-right:1px solid #a855f744;}
.stButton button {border:0; border-radius:40px; color:#fff; font-weight:600; background:linear-gradient(90deg,#7c3aed,#db2777);}
.stButton button:hover {color:#fff; filter:brightness(1.15);}
.stButton button:focus-visible {outline:3px solid #67e8f9;}
[data-testid="stTextArea"] textarea:disabled {-webkit-text-fill-color:#e8eef7;}
[data-testid="stChatMessage"] {width:100%; max-width:88%; background:#151c42; border:1px solid #7c8cff33; border-radius:4px 20px 20px 20px; padding:14px 18px;}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {flex-direction:row-reverse; margin-left:auto; width:fit-content; max-width:80%; background:linear-gradient(135deg,#6d28d9,#be185d); border:0; border-radius:20px 4px 20px 20px;}
[data-testid="stBottom"] > div {background:#070b1c;}
[data-testid="stChatInput"] {border:1px solid #a855f7; border-radius:30px; box-shadow:0 0 18px #a855f744;}
</style>
<div class="bot"><div class="icon">🚆</div><div><b>Train Delay AI Agent</b><small>Trains from Kalaburagi (KLBG) · RailCore live status, SQLite history &amp; HGBR delay model</small></div></div>
"""

st.markdown(UI, unsafe_allow_html=True)


@st.cache_data(ttl=60)
def load_overview() -> dict:
  with get_connection(DEFAULT_DB_PATH) as conn:
    summary = conn.execute("""
            SELECT
                COUNT(*) AS total_rows,
                COUNT(DISTINCT CAST(train_no AS TEXT)) AS trains,
                COUNT(DISTINCT run_date) AS dates,
                ROUND(AVG(delay_minutes), 1) AS avg_delay,
                MAX(delay_minutes) AS max_delay
            FROM train_delays
            WHERE delay_minutes IS NOT NULL;
            """).fetchone()
  return dict(summary) if summary else {}


def _normalize_station(raw: str | None) -> tuple[str | None, str | None]:
  """Return (code_or_none, warning_or_none) for RailCore's 1-6 char code rule."""
  if not raw:
    return None, None
  cleaned = raw.strip().upper()
  if not cleaned:
    return None, None
  if cleaned in STATION_ALIASES:
    mapped = STATION_ALIASES[cleaned]
    return mapped, f"Mapped '{raw.strip()}' → `{mapped}`."
  if STATION_CODE_RE.match(cleaned):
    return cleaned, None
  return None, (
      f"'{raw.strip()}' isn't a 1–6 character station code (e.g., `KLBG`, `HYB`, "
      "`SBC`); omitting it for the RailCore query."
  )


def _is_live_fallback(text: str) -> bool:
  lowered = text.lower()
  return any(
      token in lowered
      for token in (
          "live feed unreachable",
          "network error querying live status",
          "railcore error",
      )
  )


def _render_tools_badge(tools_used: list[str] | None) -> None:
  if not tools_used:
    return
  formatted = ", ".join(
      f"`{name}` ({TOOL_LABELS[name]})" if name in TOOL_LABELS else f"`{name}`"
      for name in dict.fromkeys(tools_used)
  )
  st.caption(f"Tools used: {formatted}")


def _run_agent(prompt: str, lc_history: list) -> tuple[str, list[str]]:
  result = ask_agent(prompt, chat_history=lc_history)
  if isinstance(result, tuple) and len(result) == 2:
    reply, tools_used = result
    return str(reply), [str(t) for t in (tools_used or [])]
  return str(result), []


summary = load_overview()

col1, col2, col3, col4 = st.columns(4)
col1.metric("Stored Rows", f"{summary.get('total_rows', 0):,}")
col2.metric("Tracked Trains", summary.get("trains", 0))
col3.metric("Run Dates", summary.get("dates", 0))
col4.metric(
    "Avg / Max Delay",
    f"{summary.get('avg_delay', 0)}m / {summary.get('max_delay', 0)}m",
)

with st.sidebar:
  st.subheader("Live Train Status")
  live_train_no = st.text_input("Train Number", value="17319")
  live_from = st.text_input("From Station code (optional)", value="KLBG")
  live_to = st.text_input("To Station code (optional)", value="")

  if st.button("Check Live Status", width="stretch"):
    train_no_clean = re.sub(r"\D", "", live_train_no.strip())
    if not train_no_clean:
      st.warning("Enter a numeric train number first.")
    else:
      from_code, from_note = _normalize_station(live_from)
      to_code, to_note = _normalize_station(live_to)
      notes = [n for n in (from_note, to_note) if n]
      if notes:
        st.info(" ".join(notes))

      with st.spinner("Fetching live status from RailCore..."):
        live_result = get_live_status.invoke({
            "train_no": train_no_clean,
            "from_station": from_code,
            "to_station": to_code,
        })
      st.session_state["last_live_status"] = live_result

  if "last_live_status" in st.session_state:
    last_live = st.session_state["last_live_status"]
    if _is_live_fallback(last_live):
      st.warning(
          "RailCore live feed unavailable — using SQLite snapshots & saved "
          "model predictions."
      )
    st.text_area(
        "Latest Live Output",
        value=last_live,
        height=180,
        disabled=True,
    )

  st.divider()

  if st.button("Clear Chat", width="stretch"):
    st.session_state.messages = []
    st.rerun()

if "messages" not in st.session_state:
  st.session_state.messages = []

greeting = None
if not st.session_state.messages:
  greeting = st.empty()
  with greeting.chat_message("assistant"):
    st.markdown(
        "Hi! Ask about trains from Kalaburagi (`KLBG`), live status, "
        "station snapshots, next-stop delay forecasts, averages, or bottlenecks."
    )

for msg in st.session_state.messages:
  with st.chat_message(msg["role"]):
    st.markdown(msg["content"])
    if msg["role"] == "assistant":
      _render_tools_badge(msg.get("tools_used"))

prompt = st.chat_input(
    "Ask about trains from KLBG, live status, forecasts, or bottlenecks..."
)

if prompt:
  if greeting is not None:
    greeting.empty()
  st.session_state.messages.append({"role": "user", "content": prompt})
  with st.chat_message("user"):
    st.markdown(prompt)

  lc_history = []
  for m in st.session_state.messages[:-1]:
    if m["role"] == "user":
      lc_history.append(HumanMessage(content=m["content"]))
    elif m["role"] == "assistant":
      lc_history.append(AIMessage(content=m["content"]))

  tools_used: list[str] = []
  with st.chat_message("assistant"):
    with st.spinner("Querying tools & Gemini..."):
      try:
        reply, tools_used = _run_agent(prompt, lc_history)
      except Exception as exc:
        reply = f"Error running agent: {exc}"
    st.markdown(reply)
    _render_tools_badge(tools_used)

  st.session_state.messages.append({
      "role": "assistant",
      "content": reply,
      "tools_used": tools_used,
  })