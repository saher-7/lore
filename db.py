import asyncio
import os
from datetime import datetime, timezone

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from supabase import Client, create_client

load_dotenv()

EMBEDDING_MODEL = "all-MiniLM-L6-v2"

_supabase_client: Client | None = None
_embedding_model: SentenceTransformer | None = None


def get_supabase_client() -> Client:
    global _supabase_client

    if _supabase_client is None:
        supabase_url = os.getenv("SUPABASE_URL")
        supabase_key = os.getenv("SUPABASE_KEY")

        if not supabase_url or not supabase_key:
            raise RuntimeError(
                "Missing Supabase configuration. Set SUPABASE_URL and SUPABASE_KEY."
            )

        _supabase_client = create_client(supabase_url, supabase_key)

    return _supabase_client


def get_embedding_model() -> SentenceTransformer:
    global _embedding_model

    if _embedding_model is None:
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL)

    return _embedding_model


def generate_embedding(text: str) -> list[float]:
    embedding = get_embedding_model().encode(text)
    return embedding.tolist()


async def generate_embedding_async(text: str) -> list[float]:
    return await asyncio.to_thread(generate_embedding, text)


def _normalize_timestamp(timestamp: str) -> str:
    try:
        dt = datetime.fromtimestamp(float(timestamp), tz=timezone.utc).isoformat()
    except (ValueError, TypeError):
        dt = datetime.now(tz=timezone.utc).isoformat()
    return dt


def _build_payload(
    source: str,
    channel: str,
    author: str,
    content: str,
    timestamp: str,
    metadata: dict | None,
    embedding: list[float],
) -> dict:
    return {
        "source": source,
        "channel": channel,
        "author": author,
        "content": content,
        "timestamp": _normalize_timestamp(timestamp),
        "metadata": metadata or {},
        "embedding": embedding,
    }


def _upsert_message(payload: dict) -> None:
    get_supabase_client().table("messages").upsert(
        payload,
        on_conflict="source,channel,author,content,timestamp",
        ignore_duplicates=True,
    ).execute()


def save_message(
    source: str,
    channel: str,
    author: str,
    content: str,
    timestamp: str,
    metadata: dict | None = None,
):
    """Save a message from any source into the messages table with its embedding."""
    cleaned_content = content.strip()
    if not cleaned_content:
        return

    payload = _build_payload(
        source=source,
        channel=channel,
        author=author,
        content=cleaned_content,
        timestamp=timestamp,
        metadata=metadata,
        embedding=generate_embedding(cleaned_content),
    )
    _upsert_message(payload)


async def save_message_async(
    source: str,
    channel: str,
    author: str,
    content: str,
    timestamp: str,
    metadata: dict | None = None,
):
    cleaned_content = content.strip()
    if not cleaned_content:
        return

    embedding = await generate_embedding_async(cleaned_content)
    payload = _build_payload(
        source=source,
        channel=channel,
        author=author,
        content=cleaned_content,
        timestamp=timestamp,
        metadata=metadata,
        embedding=embedding,
    )
    await asyncio.to_thread(_upsert_message, payload)


def _search_messages_sync(query_text: str, limit: int = 12):
    query_embedding = generate_embedding(query_text)
    result = get_supabase_client().rpc(
        "match_messages",
        {
            "query_embedding": query_embedding,
            "match_count": limit,
        },
    ).execute()
    return result.data or []


async def search_messages(query_text: str, limit: int = 12):
    """Vector search over messages table without blocking the event loop."""
    query_embedding = await generate_embedding_async(query_text)

    def run_rpc():
        result = get_supabase_client().rpc(
            "match_messages",
            {
                "query_embedding": query_embedding,
                "match_count": limit,
            },
        ).execute()
        return result.data or []

    return await asyncio.to_thread(run_rpc)


def get_recent_messages(limit: int = 50):
    """Fetch the most recent messages for context."""
    result = (
        get_supabase_client()
        .table("messages")
        .select("source, channel, author, content, timestamp")
        .order("timestamp", desc=True)
        .limit(limit)
        .execute()
    )
    return result.data or []
