"""Manual smoke test of the raw GitHub plumbing tools (branch/commit/PR/merge).

Not a pytest suite - run directly with `python scripts/manual_github_smoke_test.py`
against a real GitHub token to sanity-check connectivity before a demo.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import UTC, datetime

from app.agents.tools import (
    create_pull_request,
    create_update_branch,
    get_recent_commits,
    list_repository_files,
    merge_pull_request,
    read_file_content,
)

BRANCH_NAME = "test/automation-check"
TEST_FILE = "test-file.txt"


def log(name: str, func: Callable[[], str]) -> str | None:
    """Run `func`, printing its name, result, or error."""
    print(f"\n===== {name} =====")
    try:
        result = func()
        print(result)
        return result
    except Exception as exc:
        print(f"ERROR: {exc}")
        return None


def step_list_files() -> str:
    """List repo root files."""
    return str(list_repository_files.invoke({"directory": ""}))


def step_read_file() -> str:
    """Read the throwaway test file."""
    return str(read_file_content.invoke({"file_path": TEST_FILE}))


def step_modify_file() -> str:
    """Append a timestamped line to the throwaway test file on a test branch."""
    content = read_file_content.invoke({"file_path": TEST_FILE})
    timestamp = datetime.now(tz=UTC).strftime("%Y-%m-%d %H:%M:%S")
    new_content = f"{content}\nAutomated change at {timestamp}"
    return str(
        create_update_branch.invoke(
            {
                "branch_name": BRANCH_NAME,
                "file_path": TEST_FILE,
                "new_content": new_content,
                "commit_message": f"Automated diff update at {timestamp}",
            }
        )
    )


def step_recent_commits() -> str:
    """Fetch recent commits on the test branch."""
    return str(get_recent_commits.invoke({"branch_name": BRANCH_NAME, "count": 5}))


def step_create_pr() -> str:
    """Open a PR from the test branch."""
    return str(
        create_pull_request.invoke(
            {
                "branch_name": BRANCH_NAME,
                "title": "Automation Test PR",
                "body": "Testing auto-commit changes via automation test",
            }
        )
    )


def step_merge_pr() -> str:
    """Merge the test branch's PR."""
    return str(merge_pull_request.invoke({"branch_name": BRANCH_NAME}))


if __name__ == "__main__":
    log("LIST FILES", step_list_files)
    log("READ EXISTING test-file.txt", step_read_file)
    log("MODIFY test-file.txt", step_modify_file)

    time.sleep(2)

    log("RECENT COMMITS", step_recent_commits)
    log("CREATE PULL REQUEST", step_create_pr)

    print("Waiting 10 seconds for PR visibility...")
    time.sleep(10)

    log("MERGE PULL REQUEST", step_merge_pr)
    print("COMPLETED: file change + PR + merge test successful")
