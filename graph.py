"""
HDB Property Assistant - multi-agent LangGraph app.

Architecture
------------
    ROUTER (supervisor) --> SQL_AGENT        --> TOOLS --> back to SQL_AGENT
                       |--> AMENITIES_AGENT  --> TOOLS --> back to AMENITIES_AGENT
                       |--> WEB_AGENT        --> TOOLS --> back to WEB_AGENT

* SQL_AGENT       : read-only queries on a local SQLite DB (property_data.db)
* AMENITIES_AGENT : Tavily-powered neighbourhood amenity search
* WEB_AGENT       : general Tavily web research

Observability
-------------
* Langfuse  : explicit CallbackHandler passed in the run config
* LangSmith : enabled automatically through LANGSMITH_* environment variables
"""
import asyncio
import json
import os
import random
import re
import sqlite3
import sys
from pathlib import Path
from typing import Annotated, Sequence, TypedDict

from dotenv import load_dotenv

# Load .env BEFORE importing anything that reads environment variables.
load_dotenv()

# ---------------------------------------------------------------------------
# LangSmith: tracing is switched on by environment variables only.
# ---------------------------------------------------------------------------
if os.getenv("LANGSMITH_API_KEY"):
    os.environ.setdefault("LANGSMITH_TRACING", "true")
os.environ.setdefault("LANGSMITH_PROJECT", "hdb-multi-agent")
# Mirror to the legacy names so older langchain/langsmith versions also work.
os.environ.setdefault("LANGCHAIN_TRACING_V2", os.getenv("LANGSMITH_TRACING", "false"))
os.environ.setdefault("LANGCHAIN_PROJECT", os.environ["LANGSMITH_PROJECT"])
if os.getenv("LANGSMITH_API_KEY"):
    os.environ.setdefault("LANGCHAIN_API_KEY", os.environ["LANGSMITH_API_KEY"])

from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages

# Langfuse: v2 exposes langfuse.callback, v3 moved it to langfuse.langchain.
try:
    from langfuse.callback import CallbackHandler as LangfuseHandler  # v2
except ImportError:  # pragma: no cover
    try:
        from langfuse.langchain import CallbackHandler as LangfuseHandler  # v3
    except ImportError:
        LangfuseHandler = None

# Windows event loop fix
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
MODEL = os.getenv("OPENROUTER_MODEL", "moonshotai/kimi-k2-thinking")
DB_PATH = Path(__file__).with_name("property_data.db")
MAX_ROWS = 50
TOOL_TIMEOUT_S = 30

# ---------------------------------------------------------------------------
# SQLite: create + seed sample data
# ---------------------------------------------------------------------------
TOWN_BASE_PRICE = {
    "ANG MO KIO": 450_000, "BEDOK": 430_000, "BISHAN": 560_000,
    "BUKIT PANJANG": 440_000, "CLEMENTI": 500_000, "JURONG WEST": 400_000,
    "PUNGGOL": 480_000, "QUEENSTOWN": 620_000, "TAMPINES": 470_000,
    "WOODLANDS": 400_000, "YISHUN": 410_000, "TOA PAYOH": 540_000,
}
# flat type -> (price multiplier, (min sqm, max sqm))
FLAT_TYPES = {
    "3 ROOM": (0.75, (60, 75)),
    "4 ROOM": (1.00, (85, 100)),
    "5 ROOM": (1.25, (105, 125)),
    "EXECUTIVE": (1.45, (125, 150)),
}
STOREY_RANGES = ["01 TO 03", "04 TO 06", "07 TO 09", "10 TO 12", "13 TO 15", "16 TO 18"]


def init_db(db_path: Path = DB_PATH, rows_per_town: int = 20) -> None:
    """Create the resale_prices table and seed it once (idempotent)."""
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS resale_prices (
                id             INTEGER PRIMARY KEY AUTOINCREMENT,
                month          TEXT    NOT NULL,   -- 'YYYY-MM'
                town           TEXT    NOT NULL,
                flat_type      TEXT    NOT NULL,
                block          TEXT    NOT NULL,
                street_name    TEXT    NOT NULL,
                storey_range   TEXT    NOT NULL,
                floor_area_sqm REAL    NOT NULL,
                resale_price   INTEGER NOT NULL
            )
            """
        )
        (count,) = conn.execute("SELECT COUNT(*) FROM resale_prices").fetchone()
        if count == 0:
            rng = random.Random(42)  # deterministic sample data
            months = [f"{y}-{m:02d}" for y in (2024, 2025) for m in range(1, 13)]
            rows = []
            for town, base in TOWN_BASE_PRICE.items():
                for _ in range(rows_per_town):
                    flat_type, (mult, (lo, hi)) = rng.choice(list(FLAT_TYPES.items()))
                    storey = rng.choice(STOREY_RANGES)
                    storey_bonus = 1 + 0.015 * STOREY_RANGES.index(storey)
                    area = round(rng.uniform(lo, hi), 1)
                    price = int(base * mult * storey_bonus * rng.uniform(0.92, 1.12))
                    price = round(price, -3)
                    rows.append((
                        rng.choice(months), town, flat_type,
                        str(rng.randint(1, 699)),
                        f"{town.title()} Ave {rng.randint(1, 9)}",
                        storey, area, price,
                    ))
            conn.executemany(
                "INSERT INTO resale_prices "
                "(month, town, flat_type, block, street_name, storey_range, "
                "floor_area_sqm, resale_price) VALUES (?,?,?,?,?,?,?,?)",
                rows,
            )
            conn.commit()
            print(f"[db] Seeded {len(rows)} rows into {db_path.name}")
    finally:
        conn.close()


init_db()

# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------
_FORBIDDEN_SQL = re.compile(
    r"\b(insert|update|delete|drop|alter|create|attach|detach|pragma|vacuum|reindex)\b",
    re.IGNORECASE,
)

DB_SCHEMA = """Table resale_prices(
  id INTEGER, month TEXT 'YYYY-MM', town TEXT (UPPERCASE e.g. 'BUKIT PANJANG'),
  flat_type TEXT ('3 ROOM','4 ROOM','5 ROOM','EXECUTIVE'), block TEXT, street_name TEXT,
  storey_range TEXT, floor_area_sqm REAL, resale_price INTEGER)"""


@tool
def query_resale_db(sql: str) -> str:
    """Run a read-only SQL SELECT query against the HDB resale_prices SQLite database.

    Only a single SELECT (or WITH ... SELECT) statement is allowed. Results are
    capped at 50 rows and returned as JSON.

    Example: SELECT town, AVG(resale_price) AS avg_price FROM resale_prices
             WHERE flat_type = '4 ROOM' GROUP BY town ORDER BY avg_price DESC
    """
    stmt = sql.strip().rstrip(";").strip()
    if ";" in stmt:
        return "Error: only a single SQL statement is allowed."
    if not re.match(r"^(select|with)\b", stmt, re.IGNORECASE):
        return "Error: only SELECT queries are allowed."
    if _FORBIDDEN_SQL.search(stmt):
        return "Error: query contains a forbidden keyword. Only read-only SELECT is allowed."

    conn = None
    try:
        # Defence in depth: read-only URI + query_only pragma + keyword filter.
        conn = sqlite3.connect(f"file:{DB_PATH.as_posix()}?mode=ro", uri=True)
        conn.execute("PRAGMA query_only = ON")
        conn.row_factory = sqlite3.Row
        cur = conn.execute(stmt)
        rows = [dict(r) for r in cur.fetchmany(MAX_ROWS)]
        return json.dumps({"row_count": len(rows), "rows": rows}, default=str)
    except sqlite3.Error as exc:
        return f"SQL error: {exc}"
    finally:
        if conn is not None:
            conn.close()


tavily = TavilySearch(max_results=5)


@tool
def search_hdb_amenities(query: str) -> str:
    """Search for amenities near an HDB block or town using Tavily.

    Example queries:
    - "Block 123 Ang Mo Kio"
    - "Bukit Panjang"
    - "Tampines"
    """
    formatted = (
        f"amenities around {query}, Singapore HDB, nearby facilities, "
        "schools, supermarkets, malls, MRT transport"
    )
    return json.dumps(tavily.invoke({"query": formatted}), default=str)


SQL_TOOLS = [query_resale_db]
AMENITIES_TOOLS = [search_hdb_amenities, tavily]
WEB_TOOLS = [tavily]
ALL_TOOLS = {t.name: t for t in SQL_TOOLS + AMENITIES_TOOLS + WEB_TOOLS}

# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
class AgentState(TypedDict, total=False):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    next_agent: str


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
sql_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "SQL Agent. You answer questions about HDB resale prices and statistics.\n"
     "Use the query_resale_db tool ONLY (read-only SELECT). Database schema:\n"
     f"{DB_SCHEMA}\n"
     "Write correct SQLite SQL, then summarise the results clearly in plain English."),
    MessagesPlaceholder("scratch_pad"),
])

amenities_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Amenities Agent. Use search_hdb_amenities first, then tavily_search for deeper context.\n"
     "You answer: amenities, schools, malls, MRT, supermarkets near a block or town.\n"
     "Base your answer on the search results."),
    MessagesPlaceholder("scratch_pad"),
])

web_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Web Research Agent. Use tavily_search for general knowledge or non-HDB topics, "
     "and base your answer on the search results."),
    MessagesPlaceholder("scratch_pad"),
])

router_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are the Supervisor. ROUTE the user query to exactly one agent:\n"
     "- SQL_AGENT for resale/transaction/price/statistics queries\n"
     "- AMENITIES_AGENT for amenities/schools/MRT/malls/supermarkets\n"
     "- WEB_AGENT for anything else\n\n"
     "Respond with ONLY one of: SQL_AGENT AMENITIES_AGENT WEB_AGENT"),
    MessagesPlaceholder("messages"),
])

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def build_model() -> ChatOpenAI:
    return ChatOpenAI(
        api_key=os.getenv("OPENROUTER_API_KEY"),
        base_url="https://openrouter.ai/api/v1",
        model=MODEL,
        temperature=0,
    )


sql_agent = sql_prompt | build_model().bind_tools(SQL_TOOLS)
amenities_agent = amenities_prompt | build_model().bind_tools(AMENITIES_TOOLS)
web_agent = web_prompt | build_model().bind_tools(WEB_TOOLS)
router_chain = router_prompt | build_model()

VALID_ROUTES = {"SQL_AGENT", "AMENITIES_AGENT", "WEB_AGENT"}

# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------
async def router_node(state: AgentState):
    decision = await router_chain.ainvoke({"messages": state["messages"]})
    text = decision.content if isinstance(decision.content, str) else str(decision.content)
    route = "WEB_AGENT"
    for candidate in VALID_ROUTES:  # tolerate extra words around the label
        if candidate in text.upper():
            route = candidate
            break
    print(f"[router] -> {route}")
    return {"next_agent": route}


async def _run_agent(agent, state: AgentState):
    response = await agent.ainvoke({"scratch_pad": state["messages"]})
    return {"messages": [response]}


async def sql_agent_node(state: AgentState):
    return await _run_agent(sql_agent, state)


async def amenities_agent_node(state: AgentState):
    return await _run_agent(amenities_agent, state)


async def web_agent_node(state: AgentState):
    return await _run_agent(web_agent, state)


async def tool_node(state: AgentState):
    """Execute every tool call on the last AI message."""
    last = state["messages"][-1]
    outputs = []
    for tc in last.tool_calls:
        name = tc["name"]
        tool_obj = ALL_TOOLS.get(name)
        print(f"[tools] {name} {tc['args']}")
        if tool_obj is None:
            content = f"Tool '{name}' not found. Available: {list(ALL_TOOLS)}"
        else:
            try:
                result = await asyncio.wait_for(tool_obj.ainvoke(tc["args"]), timeout=TOOL_TIMEOUT_S)
                content = result if isinstance(result, str) else json.dumps(result, default=str)
            except Exception as exc:  # surface the error to the LLM instead of crashing
                content = f"Error executing {name}: {exc}"
        outputs.append(ToolMessage(content=content, name=name, tool_call_id=tc["id"]))
    return {"messages": outputs}


def next_step(state: AgentState):
    last = state["messages"][-1]
    return "TOOLS" if getattr(last, "tool_calls", None) else END


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------
def build_graph():
    wf = StateGraph(AgentState)
    wf.add_node("ROUTER", router_node)
    wf.add_node("SQL_AGENT", sql_agent_node)
    wf.add_node("AMENITIES_AGENT", amenities_agent_node)
    wf.add_node("WEB_AGENT", web_agent_node)
    wf.add_node("TOOLS", tool_node)

    wf.set_entry_point("ROUTER")
    wf.add_conditional_edges(
        "ROUTER", lambda s: s["next_agent"],
        {name: name for name in VALID_ROUTES},
    )
    for agent in VALID_ROUTES:
        wf.add_conditional_edges(agent, next_step, {"TOOLS": "TOOLS", END: END})

    # After tools run, go back to the SAME specialist (not the router).
    wf.add_conditional_edges(
        "TOOLS", lambda s: s["next_agent"],
        {name: name for name in VALID_ROUTES},
    )
    return wf.compile()


graph = build_graph()

# ---------------------------------------------------------------------------
# Observability helpers
# ---------------------------------------------------------------------------
_langfuse_handlers: list = []


def get_run_config(run_name: str = "hdb-agent-run", tags: list[str] | None = None) -> dict:
    """Config for graph.invoke/ainvoke: Langfuse handler + LangSmith metadata.

    LangSmith tracing needs no handler; it is driven by LANGSMITH_* env vars.
    """
    callbacks = []
    if LangfuseHandler is not None and os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
        handler = LangfuseHandler()
        _langfuse_handlers.append(handler)
        callbacks.append(handler)
    return {
        "callbacks": callbacks,
        "run_name": run_name,
        "tags": tags or ["hdb-agent"],
        "metadata": {"model": MODEL},
        "recursion_limit": 15,
    }


def flush_traces() -> None:
    """Make sure short-lived scripts send their traces before exiting."""
    try:
        from langfuse import get_client  # v3
        get_client().flush()
    except Exception:
        for handler in _langfuse_handlers:  # v2
            try:
                handler.flush()
            except Exception:
                pass


def final_answer(state: dict) -> str:
    """Return the text of the last AI message without tool calls."""
    for msg in reversed(state["messages"]):
        if msg.type == "ai" and not getattr(msg, "tool_calls", None):
            content = msg.content
            if isinstance(content, list):
                content = " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
            return str(content).strip()
    return ""


async def run_query(question: str, run_name: str = "hdb-agent-run") -> dict:
    """Run one question through the graph with tracing enabled."""
    config = get_run_config(run_name=run_name)
    result = await graph.ainvoke({"messages": [HumanMessage(content=question)]}, config=config)
    flush_traces()
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
async def main(user_query: str):
    print(f"\nQuery: {user_query}\n")
    state = await run_query(user_query)
    print("\n=== ANSWER ===")
    print(final_answer(state))
    return state


if __name__ == "__main__":
    query = sys.argv[1] if len(sys.argv) > 1 else "What is the average 4 ROOM resale price in BUKIT PANJANG?"
    asyncio.run(main(query))