import os
import sqlite3
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, interrupt

from src.state import AgentState
from src.tools import ALL_TOOLS, SAFE_TOOLS, WRITE_TOOL_NAMES, WRITE_TOOLS

load_dotenv()

CHECKPOINT_DB = Path("data/checkpoints.sqlite")
SYSTEM_PROMPT = (
    "You are a concise, helpful research assistant. "
    "Use `calculate` for math, `list_notes` to read saved notes, and `add_note` "
    "only when the user explicitly asks to save a note."
)


def get_llm():
    model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    llm = ChatGoogleGenerativeAI(model=model_name, api_key=os.getenv("GOOGLE_API_KEY"))
    return llm.bind_tools(ALL_TOOLS)


def agent_node(state: AgentState) -> dict:
    """Calls the LLM with bound tools and the system prompt."""
    messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
    response = get_llm().invoke(messages)
    return {"messages": [response]}


def route_after_agent(state: AgentState) -> Literal["safe_tools", "approval_gate", "__end__"]:
    """Conditional edge: route to END, safe_tools, or approval_gate."""
    last_msg = state["messages"][-1]
    if not isinstance(last_msg, AIMessage) or not last_msg.tool_calls:
        return END

    # If ANY requested tool is a write/risky action, require human approval first
    if any(tc["name"] in WRITE_TOOL_NAMES for tc in last_msg.tool_calls):
        return "approval_gate"

    return "safe_tools"


def approval_gate(state: AgentState) -> Command[Literal["write_tools", "agent"]]:
    """Pauses execution using interrupt() before any write tool runs."""
    last_msg = state["messages"][-1]
    pending_writes = [tc for tc in last_msg.tool_calls if tc["name"] in WRITE_TOOL_NAMES]

    # Payload MUST be JSON-serializable. Do NOT put DB writes in this node!
    decision = interrupt(
        {
            "question": "Approve the following write action(s)?",
            "tool_calls": [
                {"name": tc["name"], "args": tc["args"], "id": tc["id"]}
                for tc in pending_writes
            ],
        }
    )

    if str(decision).strip().lower() in {"approve", "approved", "y", "yes", "true"}:
        return Command(goto="write_tools")

    # On reject: return a ToolMessage for each pending call so the LLM stays in sync
    rejection_messages = [
        ToolMessage(
            content=f"Action '{tc['name']}' was REJECTED by the human reviewer.",
            tool_call_id=tc["id"],
        )
        for tc in pending_writes
    ]
    return Command(goto="agent", update={"messages": rejection_messages})


def build_graph(checkpointer: SqliteSaver):
    """Compiles the LangGraph StateGraph with SQLite checkpointing."""
    builder = StateGraph(AgentState)

    builder.add_node("agent", agent_node)
    builder.add_node("safe_tools", ToolNode(SAFE_TOOLS))
    builder.add_node("approval_gate", approval_gate)
    builder.add_node("write_tools", ToolNode(WRITE_TOOLS))

    builder.add_edge(START, "agent")
    builder.add_conditional_edges(
        "agent",
        route_after_agent,
        {
            "safe_tools": "safe_tools",
            "approval_gate": "approval_gate",
            END: END,
        },
    )
    builder.add_edge("safe_tools", "agent")
    builder.add_edge("write_tools", "agent")

    return builder.compile(checkpointer=checkpointer)


def open_checkpointer() -> tuple[sqlite3.Connection, SqliteSaver]:
    """Opens a persistent SQLite connection for LangGraph checkpoints."""
    CHECKPOINT_DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(CHECKPOINT_DB), check_same_thread=False)
    return conn, SqliteSaver(conn)