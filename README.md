# AI Agent with Tool Calling

An agent that decides which tools it needs, validates their arguments, executes them, and
returns a structured JSON response plus a readable summary. Built on **OpenRouter's free
tier** (`openrouter/free` — OpenRouter's auto-router that picks a free model supporting tool
calling) via its OpenAI-compatible API, exposed through a small FastAPI service.

**Flow:** user request → model picks tool(s) → validate args → execute → feed results back
to the model (it can chain more tool calls) → combine everything into one structured response.

## Tools implemented
| Tool | What it does |
|---|---|
| `calculator` | Safe `ast`-based arithmetic evaluation (no `eval()`) |
| `create_task` | Creates a task with owner/task/deadline, appended to a local JSON file |
| `document_search` | Keyword search over a small fixed in-memory document set |
| `email_draft` | Template-based subject + body generator |

All tool side effects are simulated except `create_task`, which writes to `data/tasks.json`
locally — no external systems are touched, per the assignment's "keep dangerous actions
simulated only" guidance.

## Project structure
```
ai-tool-agent/
  src/
    main.py               FastAPI app (POST /run, GET /health)
    config.py              env var loading
    services/
      agent_service.py     the decide->validate->execute->combine loop
      tools.py              tool schemas, validation, implementations
    utils/
      llm_client.py         builds the real OpenRouter (OpenAI-compatible) client
  tests/
    test_tools.py           tool-level tests, no API key needed
    test_agent_service.py   full-loop tests using a fake LLM client
  data/
    sample_inputs/          example requests
    sample_outputs/          example responses
  screenshots/
  .github/workflows/ci.yml
```

## Setup
```bash
git clone <your-repo-url>
cd ai-tool-agent
python -m venv venv && source venv/bin/activate     # or venv\Scripts\activate on Windows
pip install -r requirements.txt
cp .env.example .env      # then add your free OPENROUTER_API_KEY (openrouter.ai/keys)
```

## Run
```bash
uvicorn src.main:app --reload
```
Then open `http://127.0.0.1:8000/docs` (Swagger UI), or:
```bash
curl -X POST http://127.0.0.1:8000/run \
  -H "Content-Type: application/json" \
  -d '{"request": "Calculate 15% of a $45000 report cost, create a task for Ali to send it tomorrow, and draft a follow-up email to the client about the report."}'
```

## Test
```bash
pytest -v
```
29 tests, all pass without any API key or network access — `test_tools.py` tests the tool
functions and validation directly, `test_agent_service.py` drives the full agent loop
against a fake OpenRouter/OpenAI-shaped client that returns pre-scripted `tool_calls`
responses (same technique CI uses).
<img width="1195" height="519" alt="image" src="https://github.com/user-attachments/assets/d3bee0de-d1d8-4f1a-8da0-76ca87e00fc7" />


## Sample input → output
**Input** (`data/sample_inputs/sample_requests.json`, item 1):
> "Calculate 15% of a $45000 report cost, create a task for Ali to send the report tomorrow, and draft a follow-up email to the client about the report."

**Output** (`data/sample_outputs/sample_response_1.json`):
```json
{
  "tools_used": ["calculator", "create_task", "email_draft"],
  "calculation_result": 6750.0,
  "task": {"owner": "Ali", "task": "Send the report", "deadline": "Tomorrow"},
  "email_draft": {
    "recipient": "Client",
    "subject": "Follow-up Regarding Report",
    "body": "Hi Client,\n\nFollowing up regarding: Follow-up Regarding Report.\n\n- Report cost breakdown: 15% = $6750\n- Report will be sent tomorrow\n\nLet me know if you have any questions.\n\nBest regards"
  },
  "readable_summary": "Calculated 15% of the report cost, created a task for Ali, and drafted a follow-up email to the client."
}
```
9 more sample requests are in `data/sample_inputs/sample_requests.json`.

## Screenshots
- `screenshots/pytest.png` — full test suite passing (29/29)
- `screenshots/api_running.png` — live FastAPI request/response (`/health` + `/run`)
- `screenshots/sample_output.png` — a sample structured response

## Design notes
- **Why `openrouter/free`**: it's OpenRouter's own router that auto-selects a free model
  which supports tool calling, image understanding, and structured outputs as needed — so
  the code keeps working even as individual free models rotate in/out. You can pin a
  specific free model instead by setting `MODEL_NAME` in `.env` (e.g.
  `meta-llama/llama-3.3-70b-instruct:free`), which is worth doing if you want reproducible
  behavior rather than a random free model each call.
- **OpenAI-compatible, not Anthropic-shaped**: OpenRouter exposes an OpenAI-style
  `/chat/completions` endpoint, so tool schemas use the `{"type": "function", "function":
  {...}}` shape, and tool results are appended as `{"role": "tool", "tool_call_id": ...,
  "content": ...}` messages — this is what `agent_service.py` and the tests are built
  around.
- **Validation before execution**: every tool call is checked in `validate_args()` before
  it runs. Bad args (e.g. non-arithmetic text sent to the calculator) are rejected and the
  error is returned to the model as a tool result instead of crashing the loop or letting
  unsafe input through — see `test_invalid_tool_args_do_not_crash_the_loop`. Malformed JSON
  in a tool call's arguments is also caught (`test_malformed_json_arguments_do_not_crash_the_loop`),
  which matters more with free models than with frontier ones.
- **Multi-tool support**: the model can request several tools in one turn (tested in
  `test_multi_tool_call_in_single_turn`) or chain tools across turns
  (`test_sequential_tool_calls_across_turns`).
- **Logging**: every tool call and result is logged (tool name + args + result), visible in
  stdout and captured by the app's logger.
- **Testable without secrets**: `run_agent()` takes the LLM client as a parameter, so tests
  inject a fake client instead of needing `OPENROUTER_API_KEY` — this is also why CI can run
  without any real secret.

## What's complete
- All 4 required tools, schema-defined and independently testable.
- Full decide → validate → execute → combine loop, with multi-tool and sequential-tool
  support, built for OpenRouter's OpenAI-compatible tool-calling format.
- FastAPI wrapper (`/run`, `/health`).
- 29 automated tests (tool-level + full-loop with a mocked LLM), CI workflow running them
  on every push/PR.
- Structured JSON output matching the assignment's expected shape.

## What's pending / could be improved
- No real end-to-end run against the live OpenRouter API was captured in this repo
  (screenshots use a scripted fake client so the whole flow works without shipping a real
  key) — add your free `OPENROUTER_API_KEY` locally to see live model tool selection.
- Free models vary a lot in tool-calling reliability. If `openrouter/free` picks a model
  that ignores the tools or hallucinates arguments, pin a known-good free model instead
  (check `openrouter.ai/models?supported_parameters=tools` for current options) — the
  validation layer will catch bad arguments either way, it just can't fix a model that
  never calls the tool at all.
- `document_search` is a tiny hardcoded corpus; swapping in a real vector store (e.g. FAISS)
  would make it production-realistic.
- No auth/rate-limiting on the FastAPI endpoint — fine for a demo, not for a public deploy.
- Could add retry-with-correction: right now a validation error is reported back to the
  model once per turn but there's no explicit retry-count cap separate from `MAX_TOOL_TURNS`.

## Demo video
Not included in this bundle — record a 3–5 min screen capture showing: `.env` setup with
your OpenRouter key, `uvicorn` startup, a `/run` request in Swagger UI or curl, and
`pytest -v` passing.
