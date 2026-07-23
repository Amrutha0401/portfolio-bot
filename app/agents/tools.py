"""GitHub-backed tools the LangGraph agent invokes to inspect and edit the portfolio repo.

Every GitHub call goes through `_github_retry`, which retries only *transient*
failures (5xx, rate limits, connection errors) — never permanent client errors
like 404 or "PR already exists", which no amount of retrying would fix. Each
tool degrades to a structured error string on failure rather than raising.
"""

from __future__ import annotations

import base64
import contextlib
import json

import requests
from github import Github, GithubException
from github.Commit import Commit
from github.ContentFile import ContentFile
from github.Repository import Repository
from langchain_core.tools import tool
from loguru import logger
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from app.core.config import get_settings

CONTENT_PATH = "src/content/site-content.json"
SCHEMA_PATH = "src/content/content-schema.json"

# Exceptions a tool should catch and turn into a graceful error string.
_GITHUB_ERRORS = (GithubException, requests.exceptions.RequestException)
_REQUEST_TIMEOUT_SECONDS = 15


def _is_transient(exc: BaseException) -> bool:
    """Return True for retry-worthy failures: GitHub 5xx / rate-limit, or a connection error."""
    if isinstance(exc, GithubException):
        status = getattr(exc, "status", 0) or 0
        return status >= 500 or status == 403  # server error, or (secondary) rate limit
    return isinstance(exc, requests.exceptions.RequestException)


_github_retry = retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    retry=retry_if_exception(_is_transient),
)


def _get_repo() -> Repository:
    """Return a freshly authenticated handle to the configured portfolio repo."""
    settings = get_settings()
    client = Github(settings.github_token, timeout=_REQUEST_TIMEOUT_SECONDS)
    return client.get_repo(settings.repo_name)


def _as_single_file(contents: ContentFile | list[ContentFile], file_path: str) -> ContentFile:
    """Narrow PyGithub's `ContentFile | list[ContentFile]` to a single file, or raise."""
    if isinstance(contents, list):
        raise GithubException(
            status=404, data={"message": f"'{file_path}' is a directory"}, headers=None
        )
    return contents


@_github_retry
def _read_file(repo: Repository, file_path: str, ref: str) -> str:
    """Read and decode a file's contents at a given ref."""
    contents = _as_single_file(repo.get_contents(file_path, ref=ref), file_path)
    return contents.decoded_content.decode("utf-8")


@_github_retry
def _ensure_fresh_branch(branch_name: str) -> None:
    """Recreate `branch_name` from the current tip of main (delete if it exists).

    This is what guarantees an edit lands against up-to-date content and never
    stale branch state.
    """
    repo = _get_repo()
    main_sha = repo.get_branch("main").commit.sha
    with contextlib.suppress(GithubException):
        repo.get_git_ref(f"heads/{branch_name}").delete()
    repo.create_git_ref(ref=f"refs/heads/{branch_name}", sha=main_sha)


@_github_retry
def _commit_file(
    file_path: str, new_content: str | bytes, commit_message: str, branch_name: str
) -> str:
    """Commit `new_content` for `file_path` to an existing branch. Returns the commit SHA.

    Falls back to creating the file only when it genuinely doesn't exist (404);
    any other GitHub error propagates so `_github_retry` can decide whether it's
    transient rather than being silently mistaken for a missing file.
    """
    repo = _get_repo()
    try:
        existing = _as_single_file(repo.get_contents(file_path, ref=branch_name), file_path)
        result = repo.update_file(
            file_path, commit_message, new_content, existing.sha, branch=branch_name
        )
    except GithubException as exc:
        if (getattr(exc, "status", 0) or 0) != 404:
            raise
        result = repo.create_file(file_path, commit_message, new_content, branch=branch_name)
    commit_sha: str = result["commit"].sha
    logger.info("Committed change", file_path=file_path, branch=branch_name, commit_sha=commit_sha)
    return commit_sha


def _commit_file_to_branch(
    file_path: str, new_content: str, commit_message: str, branch_name: str
) -> str:
    """Recreate `branch_name` from main, then commit `new_content`. Returns the commit SHA.

    Branch names get reused across edits (e.g. every CGPA update recreates
    "update-cgpa"), so the returned SHA is what lets a Vercel preview lookup
    match the exact fresh deployment rather than an older one on the same branch.
    """
    _ensure_fresh_branch(branch_name)
    return _commit_file(file_path, new_content, commit_message, branch_name)


@_github_retry
def _list_directory(directory: str) -> list[ContentFile]:
    """Return the entries in a repo directory on main (retried on transient errors)."""
    contents = _get_repo().get_contents(directory, ref="main")
    return contents if isinstance(contents, list) else [contents]


@_github_retry
def _open_pull_request(branch_name: str, title: str, body: str) -> str:
    """Create a PR from `branch_name` into main (retried on transient errors)."""
    pr = _get_repo().create_pull(title=title, body=body, head=branch_name, base="main")
    return f"PR #{pr.number} created: {pr.html_url}"


@_github_retry
def _merge_branch_pr(branch_name: str) -> str:
    """Find and merge the open PR for `branch_name` (retried on transient errors)."""
    repo = _get_repo()
    pull = next(
        (p for p in repo.get_pulls(state="open", base="main") if p.head.ref == branch_name), None
    )
    if pull is None:
        return f"No open PR found for '{branch_name}'"
    pull.merge()
    return f"Merged PR #{pull.number} from {branch_name}"


@_github_retry
def _recent_commits(branch_name: str, count: int) -> list[Commit]:
    """Return the latest `count` commits on `branch_name` (retried on transient errors)."""
    return list(_get_repo().get_commits(sha=branch_name)[:count])


@tool
def list_repository_files(directory: str = "") -> str:
    """List files in a repository directory (default: repo root)."""
    try:
        items = _list_directory(directory)
        return "\n".join(f"{item.type}: {item.path}" for item in items)
    except _GITHUB_ERRORS as exc:
        logger.error("Failed to list directory", directory=directory, error=str(exc))
        return f"Error listing directory '{directory}': {exc}"


@tool
def read_file_content(file_path: str) -> str:
    """Read a file's contents from the repo's main branch."""
    try:
        return _read_file(_get_repo(), file_path, ref="main")
    except _GITHUB_ERRORS as exc:
        logger.error("Failed to read file", file_path=file_path, error=str(exc))
        return f"Error reading file '{file_path}': {exc}"


@tool
def commit_site_content(new_content: str, branch_name: str, commit_message: str) -> str:
    """Commit a full, pre-computed site-content.json body to a fresh branch.

    The new content is produced by the graph via app.agents.content_editor (pure,
    validated); this tool only performs the GitHub commit.

    Returns:
        JSON `{"status": "ok", "message": ..., "commit_sha": ...}` on success, or
        `{"status": "error", "message": ...}` on a GitHub failure. `commit_sha`
        lets the caller match the exact Vercel preview deployment for this edit.
    """
    try:
        commit_sha = _commit_file_to_branch(CONTENT_PATH, new_content, commit_message, branch_name)
        return json.dumps(
            {
                "status": "ok",
                "message": f"Committed content change to '{branch_name}'",
                "commit_sha": commit_sha,
            }
        )
    except _GITHUB_ERRORS as exc:
        logger.error("Failed to commit content", branch=branch_name, error=str(exc))
        return json.dumps({"status": "error", "message": f"Error committing: {exc}"})


@tool
def commit_code_file(
    file_path: str, new_content: str, branch_name: str, commit_message: str
) -> str:
    """Commit a full, pre-computed body for an arbitrary source file to a fresh branch.

    Used by the code lane: the graph reads the file, applies a single anchored
    edit (app.agents.code_editor), and hands the whole new file here to commit.

    Returns:
        JSON `{"status": "ok", "message": ..., "commit_sha": ...}` on success, or
        `{"status": "error", "message": ...}`.
    """
    try:
        commit_sha = _commit_file_to_branch(file_path, new_content, commit_message, branch_name)
        return json.dumps(
            {
                "status": "ok",
                "message": f"Committed change to '{file_path}' on '{branch_name}'",
                "commit_sha": commit_sha,
            }
        )
    except _GITHUB_ERRORS as exc:
        logger.error("Failed to commit code file", file_path=file_path, error=str(exc))
        return json.dumps({"status": "error", "message": f"Error committing: {exc}"})


@tool
def upload_asset_and_point(
    asset_repo_path: str,
    asset_content_b64: str,
    updated_content_json: str,
    branch_name: str,
    commit_message: str,
) -> str:
    """Commit an uploaded binary asset plus the site-content.json pointer to one branch.

    Two commits land on the freshly-recreated branch: the decoded binary at
    `asset_repo_path` (e.g. 'public/photo-ab12cd34.jpg'), then the updated
    site-content.json (which points a field at the new asset URL).

    Returns:
        JSON `{"status": "ok", "message": ..., "commit_sha": ...}` where
        commit_sha is the *final* (pointer) commit, or `{"status": "error", ...}`.
    """
    try:
        asset_bytes = base64.b64decode(asset_content_b64)
        _ensure_fresh_branch(branch_name)
        _commit_file(asset_repo_path, asset_bytes, f"Add asset {asset_repo_path}", branch_name)
        commit_sha = _commit_file(CONTENT_PATH, updated_content_json, commit_message, branch_name)
        return json.dumps(
            {
                "status": "ok",
                "message": f"Uploaded {asset_repo_path} and updated content on '{branch_name}'",
                "commit_sha": commit_sha,
            }
        )
    except (*_GITHUB_ERRORS, ValueError) as exc:
        logger.error("Failed to upload asset", asset=asset_repo_path, error=str(exc))
        return json.dumps({"status": "error", "message": f"Error uploading asset: {exc}"})


@tool
def create_update_branch(
    branch_name: str, file_path: str, new_content: str, commit_message: str
) -> str:
    """Create or update a branch with arbitrary file content (generic GitOps utility)."""
    try:
        _commit_file_to_branch(file_path, new_content, commit_message, branch_name)
        return f"Committed '{file_path}' to branch '{branch_name}'"
    except _GITHUB_ERRORS as exc:
        logger.error("Failed to commit to branch", branch=branch_name, error=str(exc))
        return f"Error committing to branch: {exc}"


@tool
def create_pull_request(branch_name: str, title: str, body: str = "") -> str:
    """Create a pull request from `branch_name` into main."""
    try:
        return _open_pull_request(branch_name, title, body)
    except _GITHUB_ERRORS as exc:
        if "already exists" in str(exc).lower():
            return f"PR already exists for '{branch_name}'"
        logger.error("Failed to create PR", branch=branch_name, error=str(exc))
        return f"Error creating PR: {exc}"


@tool
def merge_pull_request(branch_name: str) -> str:
    """Merge the open pull request from `branch_name` into main."""
    try:
        return _merge_branch_pr(branch_name)
    except _GITHUB_ERRORS as exc:
        logger.error("Failed to merge PR", branch=branch_name, error=str(exc))
        return f"Error merging PR: {exc}"


@tool
def get_recent_commits(branch_name: str = "main", count: int = 5) -> str:
    """Fetch the most recent commits from a branch."""
    try:
        commits = _recent_commits(branch_name, count)
        return "\n".join(
            f"{commit.sha[:7]} - {commit.commit.message} (by {commit.commit.author.name})"
            for commit in commits
        )
    except _GITHUB_ERRORS as exc:
        logger.error("Failed to fetch commits", branch=branch_name, error=str(exc))
        return f"Error fetching commits: {exc}"
