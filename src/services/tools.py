"""
Tool schemas + implementations + argument validation.

All side effects are simulated except create_task, which appends to a small
local JSON file so the flow is demonstrably "real" without touching any
external system (per the "keep dangerous actions simulated only" guidance).
"""

import ast
import json
import operator
import os
from datetime import datetime

from src.config import TASKS_DB_PATH

# A tiny fixed in-memory document store for document_search.
DOCUMENTS = [
    {"id": "doc1", "title": "Q3 Sales Report", "content": "Q3 revenue grew 12% driven by enterprise deals. Report attached for review."},
    {"id": "doc2", "title": "Onboarding Guide", "content": "New hires complete setup in the HR portal, then get repo and Slack access."},
    {"id": "doc3", "title": "Client Follow-up Notes", "content": "Client requested a pricing breakdown and a follow-up call next week."},
    {"id": "doc4", "title": "Expense Policy", "content": "Reimbursable expenses must be submitted within 30 days with a receipt."},
]

# ---------------------------------------------------------------------------
# Tool schemas — OpenAI function-calling format (used by OpenRouter's
# OpenAI-compatible API): {"type": "function", "function": {name, description, parameters}}
# ---------------------------------------------------------------------------

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate a numeric math expression (e.g. '45000 * 0.15'). Use for any arithmetic.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "A math expression using + - * / ( ) and numbers only."}
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_task",
            "description": "Create a task/reminder for someone with a deadline.",
            "parameters": {
                "type": "object",
                "properties": {
                    "owner": {"type": "string", "description": "Person responsible for the task."},
                    "task": {"type": "string", "description": "Short description of what needs to be done."},
                    "deadline": {"type": "string", "description": "When it's due, e.g. 'Tomorrow' or '2026-07-15'."},
                },
                "required": ["owner", "task", "deadline"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "document_search",
            "description": "Search internal documents by keyword and return the most relevant matches.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Keywords to search for."},
                    "top_k": {"type": "integer", "description": "Max number of results to return.", "default": 3},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "email_draft",
            "description": "Generate a draft email (subject + body) for a given purpose and recipient.",
            "parameters": {
                "type": "object",
                "properties": {
                    "recipient": {"type": "string", "description": "Who the email is addressed to."},
                    "subject": {"type": "string", "description": "Email subject line."},
                    "key_points": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Bullet points the email body should cover.",
                    },
                },
                "required": ["recipient", "subject", "key_points"],
            },
        },
    },
]


class ValidationError(ValueError):
    pass


def validate_args(tool_name: str, args: dict) -> None:
    if tool_name == "calculator":
        expr = args.get("expression")
        if not expr or not isinstance(expr, str):
            raise ValidationError("calculator requires a non-empty string 'expression'.")
        allowed = set("0123456789+-*/(). ")
        if not set(expr).issubset(allowed):
            raise ValidationError(f"calculator expression contains disallowed characters: {expr!r}")

    elif tool_name == "create_task":
        for field in ("owner", "task", "deadline"):
            if not args.get(field) or not isinstance(args.get(field), str):
                raise ValidationError(f"create_task requires a non-empty string '{field}'.")

    elif tool_name == "document_search":
        if not args.get("query") or not isinstance(args.get("query"), str):
            raise ValidationError("document_search requires a non-empty string 'query'.")
        top_k = args.get("top_k", 3)
        if not isinstance(top_k, int) or top_k <= 0:
            raise ValidationError("document_search 'top_k' must be a positive integer.")

    elif tool_name == "email_draft":
        if not args.get("recipient") or not isinstance(args.get("recipient"), str):
            raise ValidationError("email_draft requires a non-empty string 'recipient'.")
        if not args.get("subject") or not isinstance(args.get("subject"), str):
            raise ValidationError("email_draft requires a non-empty string 'subject'.")
        points = args.get("key_points")
        if not points or not isinstance(points, list) or not all(isinstance(p, str) for p in points):
            raise ValidationError("email_draft requires 'key_points' as a non-empty list of strings.")

    else:
        raise ValidationError(f"Unknown tool: {tool_name}")


# ---------------------------------------------------------------------------
# Safe calculator — ast-based, no eval(), only numbers and + - * / ( )
# ---------------------------------------------------------------------------

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_eval(node):
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValidationError("calculator: expression not a valid arithmetic expression.")


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------

def run_calculator(args: dict) -> dict:
    result = _safe_eval(ast.parse(args["expression"], mode="eval"))
    return {"expression": args["expression"], "result": result}


def run_create_task(args: dict) -> dict:
    task = {
        "owner": args["owner"],
        "task": args["task"],
        "deadline": args["deadline"],
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    tasks = []
    if os.path.exists(TASKS_DB_PATH):
        with open(TASKS_DB_PATH, "r") as f:
            tasks = json.load(f)
    tasks.append(task)
    os.makedirs(os.path.dirname(TASKS_DB_PATH) or ".", exist_ok=True)
    with open(TASKS_DB_PATH, "w") as f:
        json.dump(tasks, f, indent=2)
    return task


def run_document_search(args: dict) -> dict:
    query = args["query"].lower()
    top_k = args.get("top_k", 3)
    scored = []
    for doc in DOCUMENTS:
        text = (doc["title"] + " " + doc["content"]).lower()
        score = sum(text.count(word) for word in query.split())
        if score > 0:
            scored.append((score, doc))
    scored.sort(key=lambda x: x[0], reverse=True)
    results = [{"id": d["id"], "title": d["title"], "snippet": d["content"][:120]} for _, d in scored[:top_k]]
    return {"query": args["query"], "results": results}


def run_email_draft(args: dict) -> dict:
    bullets = "\n".join(f"- {p}" for p in args["key_points"])
    body = (
        f"Hi {args['recipient']},\n\n"
        f"Following up regarding: {args['subject']}.\n\n"
        f"{bullets}\n\n"
        f"Let me know if you have any questions.\n\nBest regards"
    )
    return {"recipient": args["recipient"], "subject": args["subject"], "body": body}


TOOL_FUNCTIONS = {
    "calculator": run_calculator,
    "create_task": run_create_task,
    "document_search": run_document_search,
    "email_draft": run_email_draft,
}
