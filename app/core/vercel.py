"""Real Vercel deployment lookups, replacing guessed preview-URL string templates."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
from loguru import logger
from pydantic import BaseModel
from tenacity import retry, stop_after_attempt, wait_exponential

_VERCEL_API_BASE = "https://api.vercel.com"
_POLL_ATTEMPTS = 5
_POLL_DELAY_SECONDS = 3.0


class VercelDeployment(BaseModel):
    """A single Vercel deployment matched to a git branch."""

    url: str
    state: str
    deployment_id: str


@retry(reraise=True, stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8))
async def _fetch_deployments(
    client: httpx.AsyncClient, project_id: str, team_id: str, token: str
) -> list[dict[str, Any]]:
    params: dict[str, str | int] = {"projectId": project_id, "target": "preview", "limit": 15}
    if team_id:
        params["teamId"] = team_id
    response = await client.get(
        f"{_VERCEL_API_BASE}/v6/deployments",
        params=params,
        headers={"Authorization": f"Bearer {token}"},
        timeout=10.0,
    )
    response.raise_for_status()
    deployments: list[dict[str, Any]] = response.json().get("deployments", [])
    return deployments


async def find_deployment_for_branch(
    branch_name: str, project_id: str, team_id: str, token: str, commit_sha: str | None = None
) -> VercelDeployment | None:
    """Poll Vercel for the preview deployment tied to `branch_name`.

    Args:
        branch_name: Git branch the deployment was built from.
        project_id: Vercel project id (from the project's Settings page).
        team_id: Vercel team id, or "" for a personal account.
        token: Vercel personal access token.
        commit_sha: If given, only match the deployment built from this exact
            commit. Branch names get reused across edits (e.g. every CGPA
            update recreates "update-cgpa"), so matching on branch name alone
            can return an older, already-built deployment from a previous
            edit before the fresh one has appeared in Vercel's deployment
            list - matching on the exact commit is what actually guarantees
            you get the deployment for *this* change.

    Returns:
        The matching deployment once found, or None if it never appears within
        the poll window (the caller should fall back to a "preview building"
        message rather than a guessed URL).
    """
    async with httpx.AsyncClient() as client:
        for attempt in range(_POLL_ATTEMPTS):
            deployments = await _fetch_deployments(client, project_id, team_id, token)
            match = next(
                (
                    d
                    for d in deployments
                    if d.get("meta", {}).get("githubCommitRef") == branch_name
                    and (
                        commit_sha is None or d.get("meta", {}).get("githubCommitSha") == commit_sha
                    )
                ),
                None,
            )
            if match is not None:
                return VercelDeployment(
                    url=f"https://{match['url']}",
                    state=str(match["readyState"]),
                    deployment_id=str(match["uid"]),
                )
            logger.info(
                "No matching Vercel deployment yet, retrying",
                branch=branch_name,
                commit_sha=commit_sha,
                attempt=attempt + 1,
            )
            if attempt < _POLL_ATTEMPTS - 1:
                await asyncio.sleep(_POLL_DELAY_SECONDS)
    logger.warning(
        "No matching Vercel deployment found within poll window",
        branch=branch_name,
        commit_sha=commit_sha,
    )
    return None
