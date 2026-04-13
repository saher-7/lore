import logging
import os
from datetime import datetime, timezone

import httpx
from dotenv import load_dotenv

from db import save_message_async

load_dotenv()

logger = logging.getLogger(__name__)

PAGE_SIZE = 100
MAX_SYNCED_ITEMS = 500


def extract_text(adf_node) -> str:
    """Recursively extract plain text from Jira's Atlassian Document Format (ADF)."""
    if isinstance(adf_node, str):
        return adf_node
    if not isinstance(adf_node, dict):
        return ""
    if adf_node.get("type") == "text":
        return adf_node.get("text", "")

    text_parts = []
    for child in adf_node.get("content", []):
        part = extract_text(child)
        if part:
            text_parts.append(part)
    return " ".join(text_parts).strip()


def parse_jira_timestamp(ts_str: str) -> str:
    """Convert Jira ISO timestamp to unix timestamp string."""
    try:
        dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
        return str(dt.timestamp())
    except Exception:
        return str(datetime.now(tz=timezone.utc).timestamp())


async def sync_jira_activity(days_back: int = 7):
    """
    Sync Jira tickets and their comments updated in the last N days.
    Caps writes to 500 records per run to avoid runaway syncs.
    """
    jira_url = os.getenv("JIRA_URL", "").rstrip("/")
    jira_email = os.getenv("JIRA_EMAIL", "")
    jira_token = os.getenv("JIRA_TOKEN", "")

    if not jira_url or not jira_email or not jira_token:
        return {
            "synced": 0,
            "error": "Jira sync is not configured. Set JIRA_URL, JIRA_EMAIL, and JIRA_TOKEN.",
        }

    logger.info("Starting Jira sync for the last %s days from %s", days_back, jira_url)

    synced_count = 0
    fetched_issues = 0
    total_available = 0
    start_at = 0

    async with httpx.AsyncClient(timeout=30.0) as client:
        while synced_count < MAX_SYNCED_ITEMS:
            try:
                response = await client.get(
                    f"{jira_url}/rest/api/3/search/jql",
                    auth=(jira_email, jira_token),
                    params={
                        "jql": f"updated >= -{days_back}d ORDER BY updated DESC",
                        "startAt": start_at,
                        "maxResults": PAGE_SIZE,
                        "fields": (
                            "summary,comment,assignee,status,updated,created,"
                            "reporter,priority,issuetype"
                        ),
                    },
                )
                response.raise_for_status()
            except httpx.HTTPError as exc:
                logger.exception("Jira API request failed")
                return {"synced": synced_count, "error": str(exc)}

            payload = response.json()
            issues = payload.get("issues", [])
            total_available = payload.get("total", 0)

            if not issues:
                break

            for issue in issues:
                if synced_count >= MAX_SYNCED_ITEMS:
                    break

                fetched_issues += 1
                fields = issue.get("fields", {})
                key = issue.get("key", "UNKNOWN")
                summary = fields.get("summary", "No summary")
                status = (fields.get("status") or {}).get("name", "Unknown")
                issue_type = (fields.get("issuetype") or {}).get("name", "Issue")
                priority = (fields.get("priority") or {}).get("name", "")
                reporter = fields.get("reporter") or {}
                reporter_name = reporter.get("displayName", "Unknown")
                assignee = fields.get("assignee") or {}
                assignee_name = assignee.get("displayName", "Unassigned")
                updated = fields.get("updated", "")

                ticket_content = (
                    f"{issue_type} {key}: {summary} | "
                    f"Status: {status} | Assignee: {assignee_name} | "
                    f"Reporter: {reporter_name}"
                    + (f" | Priority: {priority}" if priority else "")
                )

                await save_message_async(
                    source="jira",
                    channel=key,
                    author=assignee_name,
                    content=ticket_content,
                    timestamp=parse_jira_timestamp(updated),
                    metadata={"key": key, "status": status, "type": issue_type},
                )
                synced_count += 1

                comments = (fields.get("comment") or {}).get("comments", [])
                for comment in comments:
                    if synced_count >= MAX_SYNCED_ITEMS:
                        break

                    comment_author = (comment.get("author") or {}).get(
                        "displayName", "Unknown"
                    )
                    body = comment.get("body", "")
                    if isinstance(body, dict):
                        body = extract_text(body)

                    if not body.strip():
                        continue

                    await save_message_async(
                        source="jira",
                        channel=key,
                        author=comment_author,
                        content=f"Comment on {key} ({summary}): {body}",
                        timestamp=parse_jira_timestamp(comment.get("created", "")),
                        metadata={"key": key, "type": "comment"},
                    )
                    synced_count += 1

            start_at += PAGE_SIZE
            if start_at >= total_available or fetched_issues >= MAX_SYNCED_ITEMS:
                break

    logger.info(
        "Jira sync complete. Saved %s entries from %s available issues.",
        synced_count,
        total_available,
    )
    return {
        "synced": synced_count,
        "issues_fetched": fetched_issues,
        "capped": synced_count >= MAX_SYNCED_ITEMS,
    }
