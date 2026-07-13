"""
Tests for tools.py — pure functions, no network/API key required.
"""

import json
import os

import pytest

from src.services.tools import (
    ValidationError,
    validate_args,
    run_calculator,
    run_create_task,
    run_document_search,
    run_email_draft,
)


# ---------------------------------------------------------------------------
# calculator
# ---------------------------------------------------------------------------

def test_calculator_basic_multiplication():
    result = run_calculator({"expression": "45000 * 0.15"})
    assert result["result"] == 6750.0


def test_calculator_addition_and_parens():
    result = run_calculator({"expression": "(10 + 5) * 2"})
    assert result["result"] == 30


def test_calculator_division():
    result = run_calculator({"expression": "100 / 4"})
    assert result["result"] == 25.0


def test_calculator_rejects_non_math_characters():
    with pytest.raises(ValidationError):
        validate_args("calculator", {"expression": "import os"})


def test_calculator_rejects_empty_expression():
    with pytest.raises(ValidationError):
        validate_args("calculator", {"expression": ""})


def test_calculator_rejects_missing_field():
    with pytest.raises(ValidationError):
        validate_args("calculator", {})


def test_calculator_rejects_non_string_expression():
    with pytest.raises(ValidationError):
        validate_args("calculator", {"expression": 12345})


# ---------------------------------------------------------------------------
# create_task
# ---------------------------------------------------------------------------

def test_create_task_valid(tmp_path, monkeypatch):
    db_path = tmp_path / "tasks.json"
    monkeypatch.setattr("src.services.tools.TASKS_DB_PATH", str(db_path))
    task = run_create_task({"owner": "Ali", "task": "Send the report", "deadline": "Tomorrow"})
    assert task["owner"] == "Ali"
    assert task["task"] == "Send the report"
    assert "created_at" in task
    assert db_path.exists()
    saved = json.loads(db_path.read_text())
    assert len(saved) == 1


def test_create_task_appends_to_existing_file(tmp_path, monkeypatch):
    db_path = tmp_path / "tasks.json"
    monkeypatch.setattr("src.services.tools.TASKS_DB_PATH", str(db_path))
    run_create_task({"owner": "Ali", "task": "Task 1", "deadline": "Today"})
    run_create_task({"owner": "Sara", "task": "Task 2", "deadline": "Friday"})
    saved = json.loads(db_path.read_text())
    assert len(saved) == 2


def test_create_task_rejects_missing_owner():
    with pytest.raises(ValidationError):
        validate_args("create_task", {"task": "x", "deadline": "y"})


def test_create_task_rejects_empty_deadline():
    with pytest.raises(ValidationError):
        validate_args("create_task", {"owner": "Ali", "task": "x", "deadline": ""})


# ---------------------------------------------------------------------------
# document_search
# ---------------------------------------------------------------------------

def test_document_search_finds_relevant_doc():
    result = run_document_search({"query": "Q3 report", "top_k": 3})
    assert any(d["id"] == "doc1" for d in result["results"])


def test_document_search_respects_top_k():
    result = run_document_search({"query": "report", "top_k": 1})
    assert len(result["results"]) <= 1


def test_document_search_no_match_returns_empty():
    result = run_document_search({"query": "zzzznonexistentzzzz", "top_k": 3})
    assert result["results"] == []


def test_document_search_rejects_empty_query():
    with pytest.raises(ValidationError):
        validate_args("document_search", {"query": ""})


def test_document_search_rejects_bad_top_k():
    with pytest.raises(ValidationError):
        validate_args("document_search", {"query": "report", "top_k": -1})


def test_document_search_rejects_non_int_top_k():
    with pytest.raises(ValidationError):
        validate_args("document_search", {"query": "report", "top_k": "three"})


# ---------------------------------------------------------------------------
# email_draft
# ---------------------------------------------------------------------------

def test_email_draft_valid():
    result = run_email_draft(
        {
            "recipient": "Client",
            "subject": "Follow-up Regarding Report",
            "key_points": ["Q3 revenue grew 12%", "Report attached for review"],
        }
    )
    assert result["subject"] == "Follow-up Regarding Report"
    assert "Client" in result["body"]
    assert "Q3 revenue grew 12%" in result["body"]


def test_email_draft_rejects_missing_recipient():
    with pytest.raises(ValidationError):
        validate_args("email_draft", {"subject": "x", "key_points": ["a"]})


def test_email_draft_rejects_empty_key_points():
    with pytest.raises(ValidationError):
        validate_args("email_draft", {"recipient": "x", "subject": "y", "key_points": []})


def test_email_draft_rejects_non_list_key_points():
    with pytest.raises(ValidationError):
        validate_args("email_draft", {"recipient": "x", "subject": "y", "key_points": "not a list"})


# ---------------------------------------------------------------------------
# unknown tool
# ---------------------------------------------------------------------------

def test_unknown_tool_rejected():
    with pytest.raises(ValidationError):
        validate_args("delete_database", {})
