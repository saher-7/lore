import logging
import os

from dotenv import load_dotenv
from slack_bolt import App
from slack_bolt.adapter.fastapi import SlackRequestHandler

from db import save_message

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MAX_CONTENT_LENGTH = 4000

_slack_app: App | None = None
_handler: SlackRequestHandler | None = None
_user_cache: dict[str, str] = {}
_channel_cache: dict[str, str] = {}


def _truncate_content(text: str) -> str:
    if len(text) <= MAX_CONTENT_LENGTH:
        return text
    return f"{text[:MAX_CONTENT_LENGTH]}[truncated]"


def get_slack_app() -> App:
    global _slack_app

    if _slack_app is None:
        token = os.getenv("SLACK_BOT_TOKEN")
        signing_secret = os.getenv("SLACK_SIGNING_SECRET")

        if not token or not signing_secret:
            raise RuntimeError(
                "Missing Slack configuration. Set SLACK_BOT_TOKEN and SLACK_SIGNING_SECRET."
            )

        _slack_app = App(token=token, signing_secret=signing_secret)
        _register_handlers(_slack_app)

    return _slack_app


def get_handler() -> SlackRequestHandler:
    global _handler

    if _handler is None:
        _handler = SlackRequestHandler(get_slack_app())

    return _handler


def resolve_username(user_id: str) -> str:
    """Resolve a Slack user ID to a real name, with a small in-memory cache."""
    if user_id in _user_cache:
        return _user_cache[user_id]

    try:
        info = get_slack_app().client.users_info(user=user_id)
        username = info["user"].get("real_name") or info["user"].get("name") or user_id
        _user_cache[user_id] = username
        return username
    except Exception:
        return user_id


def resolve_channel_name(channel_id: str) -> str:
    """Resolve a Slack channel ID to a name, with a small in-memory cache."""
    if channel_id in _channel_cache:
        return _channel_cache[channel_id]

    try:
        info = get_slack_app().client.conversations_info(channel=channel_id)
        channel_name = info["channel"].get("name", channel_id)
        _channel_cache[channel_id] = channel_name
        return channel_name
    except Exception:
        return channel_id


def _register_handlers(app: App) -> None:
    @app.event("message")
    def handle_message(event, say):
        # Ignore bot/system messages.
        if event.get("bot_id") or event.get("subtype"):
            return

        user_id = event.get("user")
        if not user_id:
            return

        channel_id = event.get("channel", "")
        text = _truncate_content(event.get("text", ""))
        ts = event.get("ts", "")
        thread_ts = event.get("thread_ts")

        author = resolve_username(user_id)
        channel_name = resolve_channel_name(channel_id)

        metadata = {"channel_id": channel_id}
        if thread_ts:
            metadata["thread_ts"] = thread_ts

        logger.info("Logging Slack message from %s in #%s", author, channel_name)

        save_message(
            source="slack",
            channel=channel_name,
            author=author,
            content=text,
            timestamp=ts,
            metadata=metadata,
        )

    @app.event("app_mention")
    def handle_mention(event, say):
        """Respond when Lore is mentioned and direct users to the web UI."""
        say("Hey! Use the Lore web app to ask me questions about your organization's history.")
