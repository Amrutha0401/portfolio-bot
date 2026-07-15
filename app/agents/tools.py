"""GitHub-backed tools the LangGraph agent invokes to inspect and edit the portfolio repo."""

from __future__ import annotations

import base64
import contextlib
import json

from github import Github, GithubException
from github.Commit import Commit
from github.ContentFile import ContentFile
from github.Repository import Repository
from langchain_core.tools import tool
from loguru import logger
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from app.core.config import get_settings

CONTENT_PATH = "src/content/site-content.json"
SCHEMA_PATH = "src/content/content-schema.json"

_github_retry = retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    retry=retry_if_exception_type(GithubException),
)


def _get_repo() -> Repository:
    """Return a freshly authenticated handle to the configured portfolio repo."""
    settings = get_settings()
    client = Github(settings.github_token, timeout=15)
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
    """Commit `new_content` for `file_path` to an existing branch. Returns the commit SHA."""
    repo = _get_repo()
    try:
        existing = _as_single_file(repo.get_contents(file_path, ref=branch_name), file_path)
        result = repo.update_file(
            file_path, commit_message, new_content, existing.sha, branch=branch_name
        )
    except GithubException:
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


@tool
def list_repository_files(directory: str = "") -> str:
    """List files in a repository directory (default: repo root)."""
    try:
        repo = _get_repo()
        contents = repo.get_contents(directory, ref="main")
        items = contents if isinstance(contents, list) else [contents]
        return "\n".join(f"{item.type}: {item.path}" for item in items)
    except GithubException as exc:
        logger.error("Failed to list directory", directory=directory, error=str(exc))
        return f"Error listing directory '{directory}': {exc}"


@tool
def read_file_content(file_path: str) -> str:
    """Read a file's contents from the repo's main branch."""
    try:
        return _read_file(_get_repo(), file_path, ref="main")
    except GithubException as exc:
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
    except GithubException as exc:
        logger.error("Failed to commit content", branch=branch_name, error=str(exc))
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
    except (GithubException, ValueError) as exc:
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
    except GithubException as exc:
        logger.error("Failed to commit to branch", branch=branch_name, error=str(exc))
        return f"Error committing to branch: {exc}"


@tool
def create_pull_request(branch_name: str, title: str, body: str = "") -> str:
    """Create a pull request from `branch_name` into main."""
    try:
        repo = _get_repo()
        pr = repo.create_pull(title=title, body=body, head=branch_name, base="main")
        return f"PR #{pr.number} created: {pr.html_url}"
    except GithubException as exc:
        if "already exists" in str(exc).lower():
            return f"PR already exists for '{branch_name}'"
        logger.error("Failed to create PR", branch=branch_name, error=str(exc))
        return f"Error creating PR: {exc}"


@tool
def merge_pull_request(branch_name: str) -> str:
    """Merge the open pull request from `branch_name` into main."""
    try:
        repo = _get_repo()
        pr = next(
            (p for p in repo.get_pulls(state="open", base="main") if p.head.ref == branch_name),
            None,
        )
        if pr is None:
            return f"No open PR found for '{branch_name}'"
        pr.merge()
        return f"Merged PR #{pr.number} from {branch_name}"
    except GithubException as exc:
        logger.error("Failed to merge PR", branch=branch_name, error=str(exc))
        return f"Error merging PR: {exc}"


@tool
def get_recent_commits(branch_name: str = "main", count: int = 5) -> str:
    """Fetch the most recent commits from a branch."""
    try:
        repo = _get_repo()
        commits: list[Commit] = list(repo.get_commits(sha=branch_name)[:count])
        return "\n".join(
            f"{commit.sha[:7]} - {commit.commit.message} (by {commit.commit.author.name})"
            for commit in commits
        )
    except GithubException as exc:
        logger.error("Failed to fetch commits", branch=branch_name, error=str(exc))
        return f"Error fetching commits: {exc}"


AVAILABLE_TOOLS = [
    read_file_content,
    list_repository_files,
    commit_site_content,
    upload_asset_and_point,
    create_update_branch,
    create_pull_request,
    merge_pull_request,
    get_recent_commits,
]
