import json
import math
import os
from contextvars import ContextVar
from datetime import datetime, timezone
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import NAMESPACE_URL, uuid5

from google.adk.agents import Agent
from google.adk.agents.callback_context import CallbackContext

DATA = Path(__file__).with_name("expenses.json")
TRACES = DATA.with_name("traces.jsonl")
_eval_dir = ContextVar("expense_eval_dir", default=None)


@cache
def _eval_root():
    return TemporaryDirectory(prefix="expense-eval-")


def _select_storage(callback_context: CallbackContext) -> None:
    # Native ADK evaluations can run several sessions concurrently.
    _eval_dir.set(None)
    if callback_context.state.get("expense_eval"):
        key = uuid5(NAMESPACE_URL, callback_context.session.id)
        folder = Path(_eval_root().name) / str(key)
        folder.mkdir(exist_ok=True)
        _eval_dir.set(folder)
        if not (folder / DATA.name).exists():
            _save({"expenses": [], "budgets": {}})


def _path(file: Path) -> Path:
    folder = _eval_dir.get()
    return folder / file.name if folder else file


def _text(content) -> str:
    if not content:
        return ""
    return "".join(p.text for p in (content.parts or []) if p.text and not p.thought)


def _trace_turn(callback_context: CallbackContext) -> None:
    """Append one record for the current invocation, including all tool calls."""
    calls, outputs = [], {}
    final = ""
    for event in callback_context.session.events:
        if event.invocation_id != callback_context.invocation_id:
            continue
        if event.partial or event.author == "user":
            continue
        calls.extend(event.get_function_calls())
        for result in event.get_function_responses():
            outputs[result.id] = result.response
        if event.is_final_response() and event.content:
            final = _text(event.content)

    # Match by call ID so parallel results stay in call order.
    trace = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "user_message": _text(callback_context.user_content),
        "tool_name": [call.name for call in calls],
        "tool_args": [call.args or {} for call in calls],
        "tool_output": [outputs.get(call.id) for call in calls],
        "final_response": final,
    }
    with _path(TRACES).open("a", encoding="utf-8") as file:
        file.write(json.dumps(trace, ensure_ascii=False) + "\n")


def _load() -> dict:
    try:
        return json.loads(_path(DATA).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"expenses": [], "budgets": {}}


def _save(data: dict) -> None:
    # Replace the file only after writing the complete JSON.
    target = _path(DATA)
    temp = target.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temp.replace(target)


def _positive(value: float) -> bool:
    return math.isfinite(value) and round(value, 2) > 0


def add_expense(amount: float, category: str, note: str) -> dict:
    """Record a positive expense with its category and a short description."""
    category = category.strip().lower()
    if not _positive(amount):
        return {"error": "Amount must be finite and greater than zero after rounding to cents."}
    if not category:
        return {"error": "Category cannot be blank."}
    data = _load()
    expense = {"amount": round(amount, 2), "category": category, "note": note}
    data["expenses"].append(expense)
    _save(data)
    return {"added": expense}


def update_last_expense(
    amount: float | None = None,
    category: str | None = None,
    note: str | None = None,
) -> dict:
    """Correct only the supplied fields of the latest expense. An empty note clears it."""
    if amount is None and category is None and note is None:
        return {"error": "Supply an amount, category, or note to update."}
    if amount is not None and not _positive(amount):
        return {"error": "Amount must be finite and greater than zero after rounding to cents."}
    if category is not None and not category.strip():
        return {"error": "Category cannot be blank."}
    data = _load()
    if not data["expenses"]:
        return {"error": "No expenses to update."}
    expense = data["expenses"][-1]
    if amount is not None:
        expense["amount"] = round(amount, 2)
    if category is not None:
        expense["category"] = category.strip().lower()
    if note is not None:
        expense["note"] = note
    _save(data)
    return {"updated": expense}


def get_spending_summary(category: str | None = None) -> dict:
    """Return all-time spending and budgets for one category or all if omitted."""
    data = _load()
    budgets = data["budgets"]
    totals = dict.fromkeys(budgets, 0.0)
    for expense in data["expenses"]:
        name = expense["category"]
        totals[name] = round(totals.get(name, 0.0) + expense["amount"], 2)
    if category is not None:
        name = category.strip().lower()
        totals = {name: totals.get(name, 0.0)}
    return {
        "total": round(sum(totals.values()), 2),
        "categories": {
            name: {
                "spent": spent,
                "budget": budgets.get(name),
                "over_budget": name in budgets and spent > budgets[name],
            }
            for name, spent in totals.items()
        },
    }


def set_budget(category: str, limit: float) -> dict:
    """Set or replace a category's positive all-time spending limit."""
    category = category.strip().lower()
    if not _positive(limit):
        return {"error": "Budget limit must be finite and greater than zero after rounding to cents."}
    if not category:
        return {"error": "Category cannot be blank."}
    data = _load()
    data["budgets"][category] = round(limit, 2)
    _save(data)
    return {"category": category, "budget": data["budgets"][category]}


def delete_last_expense() -> dict:
    """Remove the most recently added expense across all categories."""
    data = _load()
    if not data["expenses"]:
        return {"error": "No expenses to delete."}
    expense = data["expenses"].pop()
    _save(data)
    return {"deleted": expense}


root_agent = Agent(
    name="expense_agent",
    before_agent_callback=_select_storage,
    after_agent_callback=_trace_turn,
    model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
    instruction=(
        "Track expenses and category budgets using the tools. Ask for missing "
        "amounts or categories when recording expenses or setting budgets. "
        "For new expenses use an empty note if omitted. For a correction to the "
        "latest expense, call update_last_expense with only the changed fields. "
        "If the target is unclear, ask before editing. Delete only on an explicit "
        "request to undo or remove the latest expense. Report tool errors honestly. "
        "After any successful changes, call get_spending_summary for all categories. "
        "Before reporting any numbers, always call get_spending_summary in this "
        "turn after the last change. Never guess totals or use remembered values. "
        "Use only the fresh summary for totals and budgets. If it fails, report "
        "the failure without numbers. Warn for each category flagged over_budget."
    ),
    tools=[add_expense, update_last_expense, get_spending_summary, set_budget, delete_last_expense],
)
