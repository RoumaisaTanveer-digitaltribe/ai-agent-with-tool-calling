"""
Tests for the agent loop in agent_service.py.

We never call the real OpenRouter/OpenAI API here - a FakeClient stands in
for it, returning pre-scripted responses shaped like the OpenAI SDK's
response objects (choice.finish_reason, choice.message.content,
choice.message.tool_calls[i].id/.function.name/.function.arguments). This
lets us fully exercise decide -> validate -> execute -> combine without any
API key or network access, which is what the CI pipeline runs.
"""

import json
from types import SimpleNamespace

from src.services.agent_service import run_agent


def _function_call(name, args_dict, call_id):
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=json.dumps(args_dict)),
    )


def _response(finish_reason, content=None, tool_calls=None):
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    choice = SimpleNamespace(finish_reason=finish_reason, message=message)
    return SimpleNamespace(choices=[choice])


class FakeClient:
    """Returns one scripted response per call, in order."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = 0

        class _Completions:
            def create(inner_self, **kwargs):
                self.calls += 1
                return self._responses.pop(0)

        class _Chat:
            def __init__(inner_self):
                inner_self.completions = _Completions()

        self.chat = _Chat()


def test_single_tool_call_flow():
    responses = [
        _response("tool_calls", tool_calls=[_function_call("calculator", {"expression": "45000 * 0.15"}, "t1")]),
        _response("stop", content="Done, calculated the value."),
    ]
    client = FakeClient(responses)
    result = run_agent("what is 15% of 45000", client=client)

    assert result["tools_used"] == ["calculator"]
    assert result["calculation_result"] == 6750.0
    assert "readable_summary" in result


def test_multi_tool_call_in_single_turn():
    responses = [
        _response(
            "tool_calls",
            tool_calls=[
                _function_call("calculator", {"expression": "45000 * 0.15"}, "t1"),
                _function_call("create_task", {"owner": "Ali", "task": "Send the report", "deadline": "Tomorrow"}, "t2"),
                _function_call(
                    "email_draft",
                    {
                        "recipient": "Client",
                        "subject": "Follow-up Regarding Report",
                        "key_points": ["Report is ready", "15% discount applied"],
                    },
                    "t3",
                ),
            ],
        ),
        _response("stop", content="All three actions completed."),
    ]
    client = FakeClient(responses)
    result = run_agent("calculate, create a task, and draft an email", client=client)

    assert set(result["tools_used"]) == {"calculator", "create_task", "email_draft"}
    assert result["calculation_result"] == 6750.0
    assert result["task"]["owner"] == "Ali"
    assert result["email_draft"]["subject"] == "Follow-up Regarding Report"


def test_sequential_tool_calls_across_turns():
    responses = [
        _response("tool_calls", tool_calls=[_function_call("document_search", {"query": "report", "top_k": 2}, "t1")]),
        _response(
            "tool_calls",
            tool_calls=[
                _function_call(
                    "email_draft",
                    {"recipient": "Client", "subject": "Re: Report", "key_points": ["See attached"]},
                    "t2",
                )
            ],
        ),
        _response("stop", content="Searched then drafted email."),
    ]
    client = FakeClient(responses)
    result = run_agent("find the report doc then draft an email about it", client=client)

    assert result["tools_used"] == ["document_search", "email_draft"]
    assert "document_search_results" in result
    assert result["email_draft"]["recipient"] == "Client"


def test_invalid_tool_args_do_not_crash_the_loop():
    responses = [
        _response("tool_calls", tool_calls=[_function_call("calculator", {"expression": "import os"}, "t1")]),
        _response("stop", content="Could not compute, invalid expression."),
    ]
    client = FakeClient(responses)
    result = run_agent("run rm -rf as a calculation", client=client)

    # tool was called but validation rejected it, so it should NOT appear in tools_used
    assert result["tools_used"] == []
    assert "calculation_result" not in result


def test_malformed_json_arguments_do_not_crash_the_loop():
    bad_call = SimpleNamespace(id="t1", function=SimpleNamespace(name="calculator", arguments="{not valid json"))
    responses = [
        _response("tool_calls", tool_calls=[bad_call]),
        _response("stop", content="Could not parse arguments."),
    ]
    client = FakeClient(responses)
    result = run_agent("break the parser", client=client)

    assert result["tools_used"] == []


def test_no_tools_needed_plain_answer():
    responses = [_response("stop", content="Hi! How can I help?")]
    client = FakeClient(responses)
    result = run_agent("hello", client=client)

    assert result["tools_used"] == []
    assert result["readable_summary"] == "Hi! How can I help?"


def test_max_turns_safety_stop():
    # Client always wants to call a tool - loop must not run forever.
    responses = [
        _response("tool_calls", tool_calls=[_function_call("calculator", {"expression": "1 + 1"}, f"t{i}")])
        for i in range(10)
    ]
    client = FakeClient(responses)
    result = run_agent("loop forever", client=client, max_turns=3)

    assert client.calls == 3
    assert "Stopped: reached max tool-call turns." in result["readable_summary"]
