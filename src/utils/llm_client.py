"""
Builds the real LLM client, pointed at OpenRouter's OpenAI-compatible API.
Kept in its own module so tests never need this import or a real API key -
they inject a fake client into run_agent() directly instead.
"""

from openai import OpenAI

from src.config import OPENROUTER_API_KEY, OPENROUTER_BASE_URL


def get_client() -> OpenAI:
    if not OPENROUTER_API_KEY:
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set. Copy .env.example to .env and add your key "
            "(get a free one at https://openrouter.ai/keys)."
        )
    return OpenAI(
        base_url=OPENROUTER_BASE_URL,
        api_key=OPENROUTER_API_KEY,
        default_headers={
            # Optional but recommended by OpenRouter for routing/analytics.
            "HTTP-Referer": "https://github.com/",
            "X-Title": "AI Agent with Tool Calling",
        },
    )
