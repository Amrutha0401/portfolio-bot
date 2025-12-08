import time
import base64
from datetime import datetime

from app.agents.tools import (
    read_file_content,
    list_repository_files,
    create_update_branch,
    replace_code_in_branch,
    upload_file_to_repo,
    create_pull_request,
    merge_pull_request,
    get_recent_commits,
)


def log(name, func):
    print(f"\n\033[96m===== {name} =====\033[0m")
    try:
        result = func()
        print(result)
        return result
    except Exception as e:
        print(f"\033[91mERROR: {e}\033[0m")
        return None


BRANCH_NAME = "test/automation-check"
TEST_FILE = "test-file.txt"


def step_list_files():
    return list_repository_files.invoke({"directory": ""})


def step_read_file():
    return read_file_content.invoke({"file_path": TEST_FILE})


def step_modify_file():
    """Read test-file.txt and append a timestamped entry"""
    content = read_file_content.invoke({"file_path": TEST_FILE})
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    new_content = content + f"\nAutomated change at {timestamp} 💫"

    return create_update_branch.invoke({
        "branch_name": BRANCH_NAME,
        "file_path": TEST_FILE,
        "new_content": new_content,
        "commit_message": f"Automated diff update at {timestamp}"
    })


def step_recent_commits():
    return get_recent_commits.invoke({"branch_name": BRANCH_NAME, "count": 5})


def step_create_pr():
    return create_pull_request.invoke({
        "branch_name": BRANCH_NAME,
        "title": "Automation Test PR",
        "body": "Testing auto-commit changes via automation test",
    })


def step_merge_pr():
    return merge_pull_request.invoke({"branch_name": BRANCH_NAME})


if __name__ == "__main__":

    log("LIST FILES", step_list_files)

    log("READ EXISTING test-file.txt", step_read_file)

    log("MODIFY test-file.txt", step_modify_file)

    time.sleep(2)

    log("RECENT COMMITS", step_recent_commits)

    pr = log("CREATE PULL REQUEST", step_create_pr)

    print("\033[93mWaiting 10 seconds for PR visibility...\033[0m")
    time.sleep(10)

    log("MERGE PULL REQUEST", step_merge_pr)

    print("\n\033[92m🎉 COMPLETED: File change + PR + merge test successful\033[0m")

