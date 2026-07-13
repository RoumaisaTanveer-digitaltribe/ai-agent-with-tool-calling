"""
Central config. All values come from environment variables (.env locally,
real secrets injected in CI/deploy). Nothing here is a hardcoded secret.
"""

import os

from dotenv import load_dotenv

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
MODEL_NAME = os.getenv("MODEL_NAME", "openrouter/free")
MAX_TOOL_TURNS = int(os.getenv("MAX_TOOL_TURNS", "6"))
TASKS_DB_PATH = os.getenv("TASKS_DB_PATH", "data/tasks.json")
