import logging
import os

import httpx
from dotenv import load_dotenv

from db import search_messages

load_dotenv()

logger = logging.getLogger(__name__)

HF_MODEL = "HuggingFaceH4/zephyr-7b-beta"
HF_API_URL = f"https://router.huggingface.co/hf-inference/models/{HF_MODEL}/v1/chat/completions"
NO_RELEVANT_RESULTS_MESSAGE = (
    "I couldn't find anything relevant in your organization's history for that question."
)

SYSTEM_PROMPT = """You are Lore, an organizational memory assistant.
You have access to your team's Slack messages and Jira ticket activity.
Your job is to answer questions about what happened, who decided what, and why.

Rules:
- Only use the context provided. Do not make things up.
- Always cite who said or did something, and when.
- Be direct and specific. No fluff, no filler phrases.
- If the context doesn't contain enough information, say so clearly.
- Format your answer in plain paragraphs.
- When referencing Jira tickets, include the ticket key (e.g. PROJ-123).
- When referencing Slack messages, mention the channel and author.
"""


def get_hf_api_key() -> str:
    api_key = os.getenv("HF_API_KEY")
    if not api_key:
        raise RuntimeError("Missing HF_API_KEY. Lore cannot answer queries without it.")
    return api_key


def format_context(results: list) -> str:
    lines = []
    for result in results:
        ts = result.get("timestamp", "unknown time")
        source = result.get("source", "?").upper()
        channel = result.get("channel", "?")
        author = result.get("author", "?")
        content = result.get("content", "")
        lines.append(f"[{source}][{channel}][{ts}] {author}: {content}")
    return "\n".join(lines)


def build_prompt(question: str, context: str) -> str:
    user_content = (
        "Context from your organization's Slack and Jira:\n\n"
        f"{context}\n\n---\n\nQuestion: {question}"
    )
    return (
        f"<s>[INST] <<SYS>>\n{SYSTEM_PROMPT}\n<</SYS>>\n\n"
        f"{user_content} [/INST]"
    )


async def answer_query(question: str) -> str:
    try:
        results = await search_messages(question, limit=12)
    except Exception as exc:
        logger.exception("Vector search failed")
        return f"Error searching organizational history: {exc}"

    if not results:
        return NO_RELEVANT_RESULTS_MESSAGE

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                HF_API_URL,
                headers={
                    "Authorization": f"Bearer {get_hf_api_key()}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": HF_MODEL,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": (
                            "Context from your organization's Slack and Jira:\n\n"
                            f"{format_context(results)}\n\n---\n\nQuestion: {question}"
                        )}
                    ],
                    "max_tokens": 600,
                    "temperature": 0.2,
                },
            )
    except httpx.TimeoutException:
        return "The model request timed out. Please try again in 20-30 seconds."
    except Exception as exc:
        logger.exception("HuggingFace request failed")
        return f"Error contacting HuggingFace API: {exc}"

    try:
        data = response.json()
    except ValueError:
        data = None

    if isinstance(data, dict) and "error" in data:
        error_message = str(data["error"])
        logger.error("HuggingFace error: %s", error_message)
        if "loading" in error_message.lower():
            return "The model is warming up. Wait 20–30 seconds and try again."
        if response.is_error:
            return f"Model error: {error_message}"

    try:
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        logger.exception("HuggingFace returned an HTTP error")
        return f"Error contacting HuggingFace API: {exc}"

    if isinstance(data, dict) and "choices" in data:
        return data["choices"][0]["message"]["content"].strip()

    return "Unexpected response from HuggingFace API."
