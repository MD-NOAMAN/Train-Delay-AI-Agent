import os
import re

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from .tools import (
    find_trains_between,
    get_delay_analytics,
    get_live_status,
    get_station_bottlenecks,
    predict_arrival_delay,
)

load_dotenv()

SYSTEM_PROMPT = """You are a grounded Train Delay AI Agent specializing in Indian Railways
delays, with focus on the Kalaburagi (KLBG) <-> Hyderabad (HYB/SC) corridor and tracked trains.

Strict tool-first rules:
- For route or "which trains go from A to B" queries, ALWAYS call `find_trains_between` first (never say trains are "not explicitly cataloged" before checking).
- For next-stop delay forecasts, ETA/delay predictions, or risk of >15m delay, ALWAYS call `predict_arrival_delay` first (and note that it is a provisional ETA-assisted HGBR baseline).
- Always use `get_live_status`, `get_delay_analytics`, and `get_station_bottlenecks` for live status, historical analytics, and bottlenecks.
- Never fabricate train numbers, arrival times, delays, or counts.
- Mention sample size (number of observations/trains/dates) when reporting SQLite analytics.
- If a train requires explicit `from`/`to` parameters (such as 57155) or a live tool errors, state that clearly without guessing.
- If `matches` is empty, say no tracked train in the current catalog connects that pair.
- For track/position questions, report only the last observed station, `is_actual` vs ETA status, and `ingested_at` freshness—never invent live GPS coordinates, physical track numbers, or platform assignments.
"""

TOOLS = [
    get_live_status,
    get_delay_analytics,
    get_station_bottlenecks,
    find_trains_between,
    predict_arrival_delay,
]
TOOL_MAP = {t.name: t for t in TOOLS}

ROUTE_PATTERN = re.compile(
    r"\b(?:trains?\s+)?(?:from\s+)?([A-Za-z]{2,20})\s+(?:to|->|-)\s+([A-Za-z]{2,20})\b",
    re.IGNORECASE,
)


def _extract_route_query(question: str) -> tuple[str, str] | None:
  match = ROUTE_PATTERN.search(question)
  if not match:
    return None
  origin, dest = match.group(1).strip(), match.group(2).strip()
  if origin.isdigit() or dest.isdigit():
    return None
  if origin.lower() in {"from", "between", "all", "any"}:
    return None
  return origin, dest


def _format_route_fallback(payload: dict) -> str:
  matches = payload.get("matches") or []
  edge_cases = payload.get("requires_explicit_from_to") or []
  origin = payload.get("origin")
  destination = payload.get("destination")

  if not matches and not edge_cases:
    return (
        f"No tracked train in the current catalog connects **{origin} ->"
        f" {destination}**."
    )

  lines = [f"Tracked trains for **{origin} -> {destination}**:"]
  for m in matches:
    stats = m.get("db_stats") or {}
    avg_delay = stats.get("avg_delay_min")
    obs = stats.get("obs_count", 0)
    latest = stats.get("latest_run_date") or "N/A"
    delay_txt = (
        f"avg delay {avg_delay}m across {obs} rows (latest: {latest})"
        if avg_delay is not None
        else "no SQLite delay rows yet"
    )
    lines.append(f"- **{m['train_no']}** ({m['name']}): {delay_txt}")

  for e in edge_cases:
    lines.append(
        f"- **{e['train_no']}** ({e['name']}): requires explicit `from`/`to`"
        " parameters in RailCore."
    )
  return "\n".join(lines)


def _normalize_ai_content(content) -> str:
  if isinstance(content, list):
    return "\n".join(
        part.get("text", "") if isinstance(part, dict) else str(part)
        for part in content
    ).strip()
  return str(content).strip()


def build_llm() -> ChatGoogleGenerativeAI:
  api_key = os.getenv("GEMINI_API_KEY")
  if not api_key:
    raise ValueError(
        "GEMINI_API_KEY is not set in the environment or .env file."
    )
  model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
  return ChatGoogleGenerativeAI(
      model=model_name,
      google_api_key=api_key,
      temperature=0.2,
  ).bind_tools(TOOLS)


def ask_agent(
    question: str, chat_history: list | None = None
) -> tuple[str, list[str]]:
  llm = build_llm()
  messages = [SystemMessage(content=SYSTEM_PROMPT)]
  if chat_history:
    messages.extend(chat_history)
  messages.append(HumanMessage(content=question))

  tools_used: list[str] = []
  reply = "Reached maximum tool-calling steps without a final answer."

  # Tool-calling loop (capped to avoid runaway loops)
  for _ in range(5):
    ai_msg = llm.invoke(messages)
    messages.append(ai_msg)

    tool_calls = getattr(ai_msg, "tool_calls", None) or []
    if not tool_calls:
      reply = _normalize_ai_content(ai_msg.content)
      break

    for call in tool_calls:
      name = call.get("name")
      args = call.get("args") or {}
      call_id = call.get("id")
      if name:
        tools_used.append(name)

      tool_fn = TOOL_MAP.get(name)
      if tool_fn is None:
        tool_output = f"Unknown tool: {name}"
      else:
        try:
          tool_output = tool_fn.invoke(args)
        except Exception as exc:
          tool_output = f"Tool error ({name}): {exc}"

      messages.append(
          ToolMessage(content=str(tool_output), tool_call_id=call_id)
      )

  # Deterministic fallback if the user asked a route question and the model skipped find_trains_between
  route_pair = _extract_route_query(question)
  if route_pair and "find_trains_between" not in tools_used:
    origin, dest = route_pair
    try:
      payload = find_trains_between.invoke(
          {"origin": origin, "destination": dest}
      )
      tools_used.append("find_trains_between")
      if isinstance(payload, dict):
        fallback_text = _format_route_fallback(payload)
        reply = (
            f"{fallback_text}\n\n{reply}"
            if reply and "Reached maximum" not in reply
            else fallback_text
        )
    except Exception as exc:
      if not reply:
        reply = f"Route lookup failed: {exc}"

  return reply, list(dict.fromkeys(tools_used))


if __name__ == "__main__":
  answer, used = ask_agent(
      "Predict the next-stop delay for train 12701."
  )
  print("Tools used:", used)
  print(answer)