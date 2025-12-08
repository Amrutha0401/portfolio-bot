from langchain_core.tools import tool
from github import Github, GithubException
from app.core.config import settings
import base64
import re


# ============================================================
# HELPER: Authenticated Repository
# ============================================================
def _get_repo():
    g = Github(settings.GITHUB_TOKEN)
    return g.get_repo(settings.REPO_NAME)


# ============================================================
# HELPER: Commit text/binary file to a branch
# ============================================================
def _commit_file_to_branch(file_path: str, new_content, commit_message: str, branch_name: str):
    repo = _get_repo()
    main_sha = repo.get_branch("main").commit.sha

    # Create branch if missing
    try:
        repo.get_branch(branch_name)
    except GithubException:
        repo.create_git_ref(ref=f"refs/heads/{branch_name}", sha=main_sha)

    # Try getting file from branch first; fallback to main
    try:
        existing = repo.get_contents(file_path, ref=branch_name)
        sha = existing.sha
        is_new_file = False
    except GithubException:
        try:
            existing = repo.get_contents(file_path, ref="main")
            sha = None
            is_new_file = True
        except:
            sha = None
            is_new_file = True

    if isinstance(new_content, str):
        new_content = new_content

    # Create or Update File
    if is_new_file:
        repo.create_file(
            path=file_path,
            message=commit_message,
            content=new_content,
            branch=branch_name
        )
        action = "created"
    else:
        repo.update_file(
            path=file_path,
            message=commit_message,
            content=new_content,
            sha=sha,
            branch=branch_name
        )
        action = "updated"

    project_name = settings.REPO_NAME.split("/")[-1]  # portfolio
    preview_url = f"https://{project_name}-git-{branch_name.replace('/', '-')}-amrutha0401s-projects.vercel.app"

    return f"✔ File {action}: {file_path}\n🌿 Branch: {branch_name}\n🔗 Preview: {preview_url}"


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
        return f"❌ Error reading file '{file_path}': {str(e)}"


@tool
def list_repository_files(directory: str = "") -> str:
    """List files in a directory (default repo root)."""
    try:
        repo = _get_repo()
        contents = repo.get_contents(directory, ref="main")
        return "\n".join([f"{c.type}: {c.path}" for c in contents]) or "Directory is empty"
    except Exception as e:
        return f"❌ Error listing directory '{directory}': {str(e)}"


@tool
def create_update_branch(branch_name: str, file_path: str, new_content: str, commit_message: str) -> str:
    """Create/update branch and commit a new file state."""
    if not re.match(r"^[\w\-/]+$", branch_name):
        return "❌ Invalid branch name format."
    return _commit_file_to_branch(file_path, new_content, commit_message, branch_name)


@tool
def replace_code_in_branch(file_path: str, find_text: str, replace_with: str, branch_name: str, commit_message: str) -> str:
    """Replace substring in file on a branch."""
    repo = _get_repo()

    try:
        file_content = repo.get_contents(file_path, ref=branch_name)
    except:
        file_content = repo.get_contents(file_path, ref="main")

    decoded = file_content.decoded_content.decode("utf-8")

    if find_text not in decoded:
        return f"❌ Text not found in {file_path}: '{find_text}'"

    new_content = decoded.replace(find_text, replace_with)
    return _commit_file_to_branch(file_path, new_content, commit_message, branch_name)


@tool
def upload_file_to_repo(file_path: str, file_content_base64: str, commit_message: str, branch_name: str) -> str:
    """Upload or replace a binary file in repo."""
    decoded = base64.b64decode(file_content_base64)
    return _commit_file_to_branch(file_path, decoded, commit_message, branch_name)


@tool
def create_pull_request(branch_name: str, title: str, body: str = "") -> str:
    """Create PR to main."""
    try:
        repo = _get_repo()
        repo.get_branch(branch_name)  # Ensure branch exists
        pr = repo.create_pull(title=title, body=body, head=branch_name, base="main")
        return f"📬 PR Created\n🌿 Branch: {branch_name}\n🔢 PR Number: {pr.number}\n🔗 URL: {pr.html_url}"
    except GithubException as e:
        if "already exists" in str(e).lower():
            return f"⚠ PR already exists for '{branch_name}'."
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
    """Fetch recent commits from branch."""
    try:
        repo = _get_repo()
        commits = repo.get_commits(sha=branch_name)[:count]
        return "\n".join([
            f"• {c.sha[:7]} - {c.commit.message} (by {c.commit.author.name})" for c in commits
        ]) or "No commits found."
    except Exception as e:
        return f"❌ Error fetching commits: {e}"


# Expose tools list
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

