import logging
import os

from groq import AsyncGroq
from dotenv import load_dotenv

from db import search_messages

load_dotenv()

logger = logging.getLogger(__name__)

GROQ_MODEL = "llama-3.1-8b-instant"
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

_groq_client: AsyncGroq | None = None


def get_groq_client() -> AsyncGroq:
    global _groq_client
    if _groq_client is None:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("Missing GROQ_API_KEY.")
        _groq_client = AsyncGroq(api_key=api_key)
    return _groq_client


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


async def answer_query(question: str) -> str:
    try:
        results = await search_messages(question, limit=12)
    except Exception as exc:
        logger.exception("Vector search failed")
        return f"Error searching organizational history: {exc}"

    if not results:
        return NO_RELEVANT_RESULTS_MESSAGE

    context = format_context(results)

    try:
        completion = await get_groq_client().chat.completions.create(
            model=GROQ_MODEL,
            temperature=0.2,
            max_tokens=600,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        "Context from your organization's Slack and Jira:\n\n"
                        f"{context}\n\n---\n\nQuestion: {question}"
                    ),
                },
            ],
        )
    except Exception as exc:
        logger.exception("Groq request failed")
        return f"Error contacting Groq API: {exc}"

    message = completion.choices[0].message.content if completion.choices else None
    return message.strip() if message else "No answer generated."
