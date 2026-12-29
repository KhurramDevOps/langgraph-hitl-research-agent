import argparse
import sys

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command

from src.graph import build_graph, open_checkpointer


def print_node_update(node_name: str, update: dict) -> None:
    """Streams readable step-by-step updates to the terminal."""
    print(f"\n[node: {node_name}]")
    if not isinstance(update, dict):
        return
    messages = update.get("messages", [])
    for msg in messages:
        if isinstance(msg, AIMessage):
            if msg.tool_calls:
                for tc in msg.tool_calls:
                    print(f"  -> Tool request: {tc['name']}({tc['args']})")
            if msg.content:
                print(f"  Assistant: {format_content(msg.content)}")
        elif isinstance(msg, ToolMessage):
            print(f"  <- Tool result ({msg.name or 'tool'}): {msg.content}")


def run_turn(graph, input_data, config: dict) -> None:
    """Streams a graph turn and handles any HITL approval interrupts."""
    pending_input = input_data

    while True:
        interrupted = False

        for event in graph.stream(pending_input, config=config, stream_mode="updates"):
            for node_name, update in event.items():
                if node_name == "__interrupt__":
                    interrupted = True
                    payload = update[0].value
                    print("\n=== HUMAN APPROVAL REQUIRED ===")
                    print(payload.get("question", "Approve action?"))
                    for tc in payload.get("tool_calls", []):
                        print(f"  - Tool: {tc['name']} | Args: {tc['args']}")
                    choice = input("Decision [approve/reject]: ").strip().lower()
                    decision = "approve" if choice in {"approve", "approved", "y", "yes"} else "reject"
                    pending_input = Command(resume=decision)
                    break
                print_node_update(node_name, update)
            if interrupted:
                break

        if not interrupted:
            break

def format_content(content) -> str:
    """Extracts plain text from either string or Gemini list-of-blocks responses."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return str(content)

def main() -> None:
    parser = argparse.ArgumentParser(description="LangGraph HITL Research Agent CLI")
    parser.add_argument(
        "--thread",
        default="session-1",
        help="Conversation thread ID for SQLite checkpoint persistence (default: session-1)",
    )
    args = parser.parse_args()

    config = {"configurable": {"thread_id": args.thread}}
    conn, checkpointer = open_checkpointer()
    graph = build_graph(checkpointer)

    print("=" * 55)
    print("LangGraph HITL Research Agent")
    print(f"Thread ID: {args.thread}  (checkpoints saved to data/checkpoints.sqlite)")
    print("Type 'exit' or 'quit' to stop.")
    print("=" * 55)

    try:
        while True:
            user_input = input("\nYou: ").strip()
            if not user_input:
                continue
            if user_input.lower() in {"exit", "quit"}:
                print(f"Session saved under thread '{args.thread}'. Resume anytime with: python app.py --thread {args.thread}")
                break

            run_turn(graph, {"messages": [HumanMessage(content=user_input)]}, config)
    except (KeyboardInterrupt, EOFError):
        print(f"\nInterrupted. Resume anytime with: python app.py --thread {args.thread}")
        sys.exit(0)
    finally:
        conn.close()


if __name__ == "__main__":
    main()