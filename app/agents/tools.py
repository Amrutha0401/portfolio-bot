from langchain_core.tools import tool
from github import Github, GithubException
from app.core.config import settings
import base64
import re


# ============================================================
# HELPER: Always fetch a fresh repo (avoids stale SHAs)
# ============================================================
def _get_repo():
    g = Github(settings.GITHUB_TOKEN)
    return g.get_repo(settings.REPO_NAME)


# ============================================================
# HELPER: Commit text/binary file to a branch (FULLY FIXED)
# ============================================================
def _commit_file_to_branch(file_path: str, new_content, commit_message: str, branch_name: str):
    """
    Creates a fresh branch from the latest main commit, deletes old copies,
    safely commits changes, and returns a correct Vercel preview URL.
    """

    # ALWAYS re-fetch repo (no stale SHA)
    repo = Github(settings.GITHUB_TOKEN).get_repo(settings.REPO_NAME)

    # ALWAYS get latest main SHA freshly
    try:
        main_branch = repo.get_branch("main")
        main_sha = main_branch.commit.sha
    except Exception as e:
        return f"❌ Unable to fetch main branch: {e}"

    # Delete branch if it already exists (prevents outdated content)
    try:
        existing_branch = repo.get_branch(branch_name)
        ref = repo.get_git_ref(f"heads/{branch_name}")
        ref.delete()
    except GithubException:
        # Branch does not exist → good
        pass

    # Create fresh branch from latest MAIN
    repo.create_git_ref(ref=f"refs/heads/{branch_name}", sha=main_sha)

    # Attempt reading file from freshly created branch
    try:
        existing_file = repo.get_contents(file_path, ref=branch_name)
        sha = existing_file.sha
        is_new_file = False
    except GithubException:
        # Not in branch → check main
        try:
            existing_file = repo.get_contents(file_path, ref="main")
            sha = None
            is_new_file = True
        except GithubException:
            sha = None
            is_new_file = True

    # Prepare content
    if isinstance(new_content, bytes):
        content_to_write = new_content.decode("utf-8")
    else:
        content_to_write = new_content

    # Create or update file
    try:
        if is_new_file:
            repo.create_file(
                path=file_path,
                message=commit_message,
                content=content_to_write,
                branch=branch_name
            )
            action = "created"
        else:
            repo.update_file(
                path=file_path,
                message=commit_message,
                content=content_to_write,
                sha=sha,
                branch=branch_name
            )
            action = "updated"
    except Exception as e:
        return f"❌ File commit failed: {e}"

    # CORRECT vercel project name
    project_name = "amrutha-p"  # your actual project

    preview_url = (
        f"https://{project_name}-git-{branch_name.replace('/', '-')}"
        f"-amrutha0401s-projects.vercel.app"
    )

    return (
        f"✔ File {action}: {file_path}\n"
        f"🌿 Branch: {branch_name}\n"
        f"🔗 Preview: {preview_url}"
    )


# ============================================================
# TOOLS
# ============================================================

@tool
def read_file_content(file_path: str) -> str:
    """Read file contents from GitHub main branch."""
    try:
        repo = _get_repo()
        contents = repo.get_contents(file_path, ref="main")
        return contents.decoded_content.decode()
    except Exception as e:
        return f"❌ Error reading file '{file_path}': {e}"


@tool
def list_repository_files(directory: str = "") -> str:
    """List files in a directory (default repo root)."""
    try:
        repo = _get_repo()
        contents = repo.get_contents(directory, ref="main")
        return "\n".join([f"{c.type}: {c.path}" for c in contents])
    except Exception as e:
        return f"❌ Error listing directory '{directory}': {e}"


@tool
def create_update_branch(branch_name: str, file_path: str, new_content: str, commit_message: str) -> str:
    """Create/update branch and commit new file content."""
    if not re.match(r"^[\w\-/]+$", branch_name):
        return "❌ Invalid branch name format."
    return _commit_file_to_branch(file_path, new_content, commit_message, branch_name)


@tool
def replace_code_in_branch(file_path: str, find_text: str, replace_with: str, branch_name: str, commit_message: str) -> str:
    """Replace substring in a file on a dedicated branch (safe)."""
    repo = _get_repo()

    # Always try getting from branch, else fallback to main
    try:
        file_content = repo.get_contents(file_path, ref=branch_name)
    except GithubException:
        file_content = repo.get_contents(file_path, ref="main")

    decoded = file_content.decoded_content.decode("utf-8")

    if find_text not in decoded:
        return f"❌ Text not found: '{find_text}' in {file_path}"

    new_content = decoded.replace(find_text, replace_with)

    return _commit_file_to_branch(file_path, new_content, commit_message, branch_name)


@tool
def upload_file_to_repo(file_path: str, file_content_base64: str, commit_message: str, branch_name: str) -> str:
    """Upload binary file to repo."""
    decoded = base64.b64decode(file_content_base64)
    return _commit_file_to_branch(file_path, decoded, commit_message, branch_name)


@tool
def create_pull_request(branch_name: str, title: str, body: str = "") -> str:
    """Create PR to main."""
    try:
        repo = _get_repo()
        repo.get_branch(branch_name)
        pr = repo.create_pull(title=title, body=body, head=branch_name, base="main")
        return (
            f"📬 PR Created\n"
            f"🌿 Branch: {branch_name}\n"
            f"🔢 PR Number: {pr.number}\n"
            f"🔗 URL: {pr.html_url}"
        )
    except GithubException as e:
        if "already exists" in str(e).lower():
            return f"⚠️ PR already exists for '{branch_name}'"
        return f"❌ Error creating PR: {e}"


@tool
def merge_pull_request(branch_name: str) -> str:
    """Merge open PR from branch."""
    try:
        repo = _get_repo()
        pulls = repo.get_pulls(state="open", base="main")

        pr = next((p for p in pulls if p.head.ref == branch_name), None)
        if not pr:
            return f"❌ No open PR found for '{branch_name}'."

        pr.merge()
        return f"🎉 MERGED: PR #{pr.number} from {branch_name}"
    except Exception as e:
        return f"❌ Error merging: {e}"


@tool
def get_recent_commits(branch_name: str = "main", count: int = 5) -> str:
    """Fetch recent commits from a branch."""
    try:
        repo = _get_repo()
        commits = repo.get_commits(sha=branch_name)[:count]
        return "\n".join(
            [f"• {c.sha[:7]} - {c.commit.message} (by {c.commit.author.name})" for c in commits]
        )
    except Exception as e:
        return f"❌ Error fetching commits: {e}"


AVAILABLE_TOOLS = [
    read_file_content,
    list_repository_files,
    create_update_branch,
    replace_code_in_branch,
    upload_file_to_repo,
    create_pull_request,
    merge_pull_request,
    get_recent_commits,
]

