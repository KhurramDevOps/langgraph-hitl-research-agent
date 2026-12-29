import ast
import operator
import sqlite3
from pathlib import Path
from langchain_core.tools import tool

DB_PATH = Path("data/notes.db")

# Safe AST operators for the calculator
_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def _eval_expr(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_expr(node.left), _eval_expr(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_expr(node.operand))
    raise ValueError("Unsupported mathematical expression")


def init_notes_db() -> None:
    """Create the notes table in SQLite if it doesn't exist yet."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS notes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )


# --- SAFE TOOLS (read-only, run automatically) ---

@tool
def calculate(expression: str) -> str:
    """Safely evaluate a basic math expression like '(25 * 4) + 10'."""
    try:
        tree = ast.parse(expression, mode="eval")
        result = _eval_expr(tree.body)
        return str(result)
    except Exception as e:
        return f"Calculation error: {e}"


@tool
def list_notes() -> str:
    """List all saved research notes from the SQLite database."""
    init_notes_db()
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            "SELECT id, title, content, created_at FROM notes ORDER BY id DESC"
        ).fetchall()
    if not rows:
        return "No notes found."
    return "\n".join(f"[{r[0]}] {r[1]}: {r[2]} ({r[3]})" for r in rows)


# --- RISKY TOOLS (write actions, require human approval) ---

@tool
def add_note(title: str, content: str) -> str:
    """Save a new research note into the SQLite database. Requires human approval."""
    init_notes_db()
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.execute(
            "INSERT INTO notes (title, content) VALUES (?, ?)",
            (title, content),
        )
        note_id = cursor.lastrowid
    return f"Saved note #{note_id}: '{title}'"


# Export categorized tool lists so the graph can enforce HITL on write tools
SAFE_TOOLS = [calculate, list_notes]
WRITE_TOOLS = [add_note]
ALL_TOOLS = SAFE_TOOLS + WRITE_TOOLS
WRITE_TOOL_NAMES = {t.name for t in WRITE_TOOLS}