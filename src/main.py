"""
FastAPI entrypoint.

Run: uvicorn src.main:app --reload
Docs: http://127.0.0.1:8000/docs
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.services.agent_service import run_agent
from src.utils.llm_client import get_client

app = FastAPI(
    title="AI Agent with Tool Calling",
    description="Decides which tools to call, validates args, executes them, and returns a structured response.",
    version="1.0.0",
)


class AgentRequest(BaseModel):
    request: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/run")
def run(payload: AgentRequest):
    if not payload.request or not payload.request.strip():
        raise HTTPException(status_code=422, detail="'request' must be a non-empty string.")
    try:
        client = get_client()
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))

    result = run_agent(payload.request, client=client)
    return result
