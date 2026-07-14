"""GitHub-backed tools the LangGraph agent invokes to inspect and edit the portfolio repo."""

from __future__ import annotations

import contextlib
import json

from github import Github, GithubException
from github.Commit import Commit
from github.ContentFile import ContentFile
from github.Repository import Repository
from langchain_core.tools import tool
from loguru import logger
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from app.agents.content_editor import apply_edit, load_manifest
from app.core.config import get_settings

_CONTENT_PATH = "src/content/site-content.json"
_MANIFEST_PATH = "src/content/content-manifest.json"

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
def _commit_file_to_branch(
    file_path: str, new_content: str, commit_message: str, branch_name: str
) -> str:
    """Commit `new_content` for `file_path` to a fresh branch cut from the latest main.

    Recreates `branch_name` from the current tip of main every time, so stale
    branch state can never cause a commit to land against outdated content.

    Returns:
        The SHA of the new commit. Branch names get reused across edits (e.g.
        every CGPA update recreates "update-cgpa"), so a Vercel preview lookup
        that only matches on branch name can return an older, already-built
        deployment from a previous edit to the same branch. Matching on this
        exact commit SHA instead is what actually guarantees the fresh preview.
    """
    repo = _get_repo()
    main_sha = repo.get_branch("main").commit.sha

    with contextlib.suppress(GithubException):
        repo.get_git_ref(f"heads/{branch_name}").delete()

    repo.create_git_ref(ref=f"refs/heads/{branch_name}", sha=main_sha)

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
def apply_content_edit(
    target_field: str, new_value: str, branch_name: str, commit_message: str
) -> str:
    """Edit one manifest-declared field in site-content.json and commit it to a branch.

    Args:
        target_field: Manifest field path, e.g. 'education.entries[0].cgpa'.
        new_value: The new value, as a string.
        branch_name: Branch to commit the change to.
        commit_message: Commit message for the change.

    Returns:
        JSON: `{"status": "ok", "message": ..., "commit_sha": ...}` on success,
        or `{"status": "error", "message": ...}` on failure. `commit_sha` lets
        the caller look up the exact Vercel deployment for this edit, rather
        than an older deployment that happens to share the same branch name.
    """
    try:
        repo = _get_repo()
        manifest = load_manifest(_read_file(repo, _MANIFEST_PATH, ref="main"))
        content_json = _read_file(repo, _CONTENT_PATH, ref="main")
        updated_json = apply_edit(content_json, manifest, target_field, new_value)
        commit_sha = _commit_file_to_branch(
            _CONTENT_PATH, updated_json, commit_message, branch_name
        )
        return json.dumps(
            {
                "status": "ok",
                "message": f"Updated '{target_field}' on branch '{branch_name}'",
                "commit_sha": commit_sha,
            }
        )
    except ValueError as exc:
        logger.warning("Rejected invalid content edit", target_field=target_field, error=str(exc))
        return json.dumps({"status": "error", "message": str(exc)})
    except GithubException as exc:
        logger.error("Failed to apply content edit", target_field=target_field, error=str(exc))
        return json.dumps({"status": "error", "message": f"Error applying edit: {exc}"})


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
    apply_content_edit,
    create_update_branch,
    create_pull_request,
    merge_pull_request,
    get_recent_commits,
]
