from typing import Annotated, TypedDict
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """Explicit state schema shared across all nodes in the LangGraph workflow."""

    # add_messages is a reducer: it appends new messages and updates existing ones by ID
    messages: Annotated[list[AnyMessage], add_messages]