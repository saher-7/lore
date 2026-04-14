import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from db import get_recent_messages
from jira_sync import sync_jira_activity
from query import answer_query
from slack_bot import get_handler

load_dotenv()

REQUIRED_ENV_VARS = [
    "SUPABASE_URL",
    "SUPABASE_KEY",
    "SLACK_BOT_TOKEN",
    "SLACK_SIGNING_SECRET",
    "GROQ_API_KEY",
]


def validate_environment() -> None:
    missing = [name for name in REQUIRED_ENV_VARS if not os.getenv(name)]
    if missing:
        raise RuntimeError(
            "Missing required environment variables: " + ", ".join(sorted(missing))
        )


def get_cors_origins() -> list[str]:
    raw_value = os.getenv("CORS_ORIGINS", "")
    if not raw_value.strip():
        return ["http://localhost:3000"]

    origins = [origin.strip() for origin in raw_value.split(",") if origin.strip()]
    if "*" in origins:
        raise RuntimeError("CORS_ORIGINS cannot contain '*' in Lore.")

    return origins or ["http://localhost:3000"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    validate_environment()
    get_handler()
    from db import get_embedding_model

    get_embedding_model()
    yield


app = FastAPI(title="Lore API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=get_cors_origins(),
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-Admin-Key"],
)


class QueryRequest(BaseModel):
    question: str


class SyncRequest(BaseModel):
    days_back: int = 7


@app.post("/slack/events")
async def slack_events(req: Request):
    """Slack event webhook. Slack Bolt handles verification and routing."""
    return await get_handler().handle(req)


@app.post("/query")
async def query(req: QueryRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    answer = await answer_query(req.question)
    return {"answer": answer}


@app.post("/sync/jira")
async def sync_jira(req: SyncRequest = SyncRequest()):
    result = await sync_jira_activity(days_back=req.days_back)
    return {"status": "ok", **result}


@app.get("/recent")
async def recent(limit: int = 20, x_admin_key: str | None = Header(default=None)):
    """Return recent messages for debugging when an admin key is configured."""
    admin_key = os.getenv("LORE_ADMIN_KEY")
    if not admin_key:
        raise HTTPException(status_code=503, detail="Admin endpoint disabled")

    if x_admin_key != admin_key:
        raise HTTPException(status_code=401, detail="Unauthorized")

    messages = get_recent_messages(limit=limit)
    return {"count": len(messages), "messages": messages}


@app.get("/health")
async def health():
    return {"status": "running"}


@app.get("/debug/jira")
async def debug_jira():
    return {
        "jira_url": os.getenv("JIRA_URL", "NOT SET"),
        "jira_email": os.getenv("JIRA_EMAIL", "NOT SET"),
        "jira_token_set": bool(os.getenv("JIRA_TOKEN")),
    }
