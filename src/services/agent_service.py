"""
The agent loop itself, using OpenRouter's OpenAI-compatible chat completions API.

Flow: user request -> model decides which tool(s) to call -> validate args
-> execute tool -> feed results back to the model -> model may call more
tools -> once it stops calling tools, flatten results into a structured
response + readable summary.

`client` is injected so this is testable without a real API key (see
tests/test_agent_service.py, which passes a fake client shaped like the
OpenAI SDK's response objects).
"""

import json
import logging

from src.config import MAX_TOOL_TURNS, MODEL_NAME
from src.services.tools import TOOL_SCHEMAS, TOOL_FUNCTIONS, validate_args, ValidationError

logger = logging.getLogger("tool_agent")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

SYSTEM_PROMPT = (
    "You are an assistant that completes tasks by calling tools. "
    "Break the user's request into the tools needed, call them (you may call "
    "several, including several of the same tool), and once you have all the "
    "results, reply with a short natural-language summary of what was done. "
    "Never fabricate a tool result yourself - always call the tool."
)


def run_agent(user_request: str, client, max_turns: int = MAX_TOOL_TURNS) -> dict:
    """client must expose client.chat.completions.create(...) matching the OpenAI SDK shape
    (this is what OpenRouter's OpenAI-compatible API returns)."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_request},
    ]
    tools_used = []
    tool_results_by_name = {}

    for _ in range(max_turns):
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            tools=TOOL_SCHEMAS,
            tool_choice="auto",
        )

        choice = response.choices[0]
        message = choice.message
        tool_calls = getattr(message, "tool_calls", None)

        if choice.finish_reason != "tool_calls" or not tool_calls:
            final_text = message.content or ""
            return _build_final_response(final_text, tools_used, tool_results_by_name)

        # keep the assistant turn (with its tool_calls) in history
        messages.append(
            {
                "role": "assistant",
                "content": message.content,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in tool_calls
                ],
            }
        )

        for tc in tool_calls:
            tool_name = tc.function.name
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError as e:
                logger.warning("BAD JSON ARGS -> %s | error=%s", tool_name, str(e))
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps({"error": f"Invalid JSON arguments: {e}"}),
                    }
                )
                continue

            logger.info("TOOL CALL -> %s | args=%s", tool_name, json.dumps(args))

            try:
                validate_args(tool_name, args)
                result = TOOL_FUNCTIONS[tool_name](args)
                logger.info("TOOL RESULT <- %s | result=%s", tool_name, json.dumps(result))
                tools_used.append(tool_name)
                tool_results_by_name[tool_name] = result
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result)})
            except ValidationError as e:
                logger.warning("VALIDATION FAILED -> %s | error=%s", tool_name, str(e))
                messages.append(
                    {"role": "tool", "tool_call_id": tc.id, "content": json.dumps({"error": str(e)})}
                )

    return _build_final_response("Stopped: reached max tool-call turns.", tools_used, tool_results_by_name)


def _build_final_response(summary_text: str, tools_used: list, results: dict) -> dict:
    structured = {"tools_used": tools_used}

    if "calculator" in results:
        structured["calculation_result"] = results["calculator"]["result"]
    if "create_task" in results:
        structured["task"] = {
            "owner": results["create_task"]["owner"],
            "task": results["create_task"]["task"],
            "deadline": results["create_task"]["deadline"],
        }
    if "document_search" in results:
        structured["document_search_results"] = results["document_search"]["results"]
    if "email_draft" in results:
        structured["email_draft"] = {
            "recipient": results["email_draft"]["recipient"],
            "subject": results["email_draft"]["subject"],
            "body": results["email_draft"]["body"],
        }

    structured["readable_summary"] = summary_text
    return structured
