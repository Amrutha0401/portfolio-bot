import json
import operator
import re
from typing import Annotated, List, TypedDict, Optional

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, BaseMessage, AIMessage
from langgraph.graph import StateGraph, END, START
from langgraph.checkpoint.memory import MemorySaver

from app.core.config import settings
from app.agents.tools import (
    read_file_content,
    replace_code_in_branch,
    merge_pull_request,
    create_pull_request,
    list_repository_files,
)


# --------- STATE ---------
class GitOpsState(TypedDict):
    messages: Annotated[List[BaseMessage], operator.add]
    next_action: Optional[str]
    target_file: Optional[str]
    find_text: Optional[str]
    replace_text: Optional[str]
    branch_name: Optional[str]
    commit_message: Optional[str]
    repo_structure: Optional[str]
    file_content: Optional[str]
    preview_url: Optional[str]
    user_decision: Optional[str]
    retry_count: Annotated[int, operator.add]


# --------- MODEL ---------
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=settings.GROQ_API_KEY,
    temperature=0,
)


# --------- PROMPT ---------
PLANNER_SYSTEM_PROMPT = """You are a GitOps Planner. You must respond with ONLY valid JSON, no markdown formatting.

RULES:
- When updating a numeric value (example CGPA), DO NOT replace the label.
- Only modify the number following the label.
- Always read file content before planning the edit.
- Preserve original code formatting and structure.

CONTEXT:
- Files: {repo_structure}
- Content: {file_content}

RESPOND WITH ONE OF THESE JSON FORMATS (NO MARKDOWN BACKTICKS):

To explore:
{{"next_action": "list", "target_file": "src/app"}}

To read:
{{"next_action": "read", "target_file": "src/app/page.tsx"}}

To edit:
{{"next_action": "edit", "target_file": "src/app/page.tsx", "branch_name": "update-cgpa", "commit_message": "Update CGPA", "find_text": "CGPA: 8.71", "replace_text": "CGPA: 9.0"}}
"""


# --------- JSON HELPER ---------
def extract_json(text: str) -> dict:
    """Extract JSON from LLM response with multiple fallback strategies."""
    text = text.strip()
    text = re.sub(r'^```json\s*', '', text)
    text = re.sub(r'^```\s*', '', text)
    text = re.sub(r'\s*```$', '', text)

    # direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # find first {...}
    json_match = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', text)
    if json_match:
        try:
            return json.loads(json_match.group(0))
        except json.JSONDecodeError:
            pass

    # last resort: key-value pairs
    try:
        pairs = re.findall(r'"([^"]+)":\s*"([^"]*)"', text)
        if pairs:
            return dict(pairs)
    except Exception:
        pass

    raise json.JSONDecodeError("Could not extract valid JSON", text, 0)


# --------- PLANNER NODE ---------
def planner_node(state: GitOpsState):
    print("\n🧠 --- PLANNER NODE ---")

    # 1) Handle manual YES / NO first
    last_msg = state["messages"][-1] if state.get("messages") else None
    if isinstance(last_msg, HumanMessage):
        txt = last_msg.content.strip().lower()

        # YES => go straight to deploy
        if txt.startswith("yes"):
            print("✅ User approved: YES -> deploy")
            return {"next_action": "deploy"}

        # NO => do NOT deploy, just let planner re-plan using feedback
        # (feedback is already in messages)
        if txt.startswith("no"):
            print("⚠ User rejected: NO -> re-plan")

    # 2) Retry guard
    retry_count = state.get("retry_count", 0)
    if retry_count > 3:
        print("❌ Max retries reached")
        return {
            "next_action": "error",
            "messages": [AIMessage(content="Error: Unable to parse plan after multiple attempts.")],
        }

    repo_structure = state.get("repo_structure", "None")
    file_content = state.get("file_content", "None")

    prompt = PLANNER_SYSTEM_PROMPT.format(
        repo_structure=repo_structure,
        file_content=file_content[:2000] if file_content else "None",
    )

    messages = [SystemMessage(content=prompt)] + state["messages"]

    try:
        response = llm.invoke(messages)
        print(f"Raw LLM Response: {response.content[:200]}...")
        plan = extract_json(response.content)

        if "next_action" not in plan:
            raise ValueError("Missing 'next_action' in plan")

        print(f"✅ Plan decided: {plan}")
        return plan

    except (json.JSONDecodeError, ValueError) as e:
        print(f"❌ JSON Error: {e}")
        return {
            "next_action": "retry",
            "retry_count": 1,
            "messages": [
                HumanMessage(
                    content='Your response must be ONLY valid JSON with no markdown. Include at least {"next_action": "list|read|edit"}.'
                )
            ],
        }

    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return {"next_action": "error", "messages": [AIMessage(content=f"Error: {str(e)}")]}


# --------- EXECUTOR NODE ---------
def executor_node(state: GitOpsState):
    action = state.get("next_action")
    target = state.get("target_file")

    print(f"\n🛠️ EXECUTOR ({action})")

    try:
        if action == "list":
            structure = list_repository_files.invoke(target or "")
            return {
                "repo_structure": structure,
                "messages": [HumanMessage(content=f"Files listed for: {target or 'root'}")],
            }

        if action == "read":
            content = read_file_content.invoke(target)
            return {
                "file_content": content,
                "messages": [HumanMessage(content=f"Read file: {target}")],
            }

        if action == "edit":
            print("Running safe replacement edit...")
            _ = replace_code_in_branch.invoke({
                "file_path": target,
                "find_text": state["find_text"],
                "replace_with": state["replace_text"],
                "branch_name": state["branch_name"],
                "commit_message": state["commit_message"],
            })

            # --- Preview URL generation via config ---
            # Set these in settings.py / env:
            # VERCEL_PROJECT_NAME = "portfolio"
            # VERCEL_TEAM_SLUG = "amrutha0401s-projects"
            project = getattr(settings, "VERCEL_PROJECT_NAME", settings.REPO_NAME.split("/")[-1])
            team = getattr(settings, "VERCEL_TEAM_SLUG", "amrutha0401s-projects")

            safe_branch = state["branch_name"].replace("/", "-")
            preview_url = f"https://{project}-git-{safe_branch}-{team}.vercel.app"
            print(f"📦 Preview URL: {preview_url}")

            return {
                "next_action": "await_approval",
                "preview_url": preview_url,
                "messages": [
                    AIMessage(
                        content=json.dumps(
                            {
                                "status": "AWAITING_APPROVAL",
                                "branch": state["branch_name"],
                                "preview_url": preview_url,
                                "instructions": "Review the preview URL (may take 1–2 min). Reply YES to merge or NO with feedback.",
                            },
                            indent=2,
                        )
                    )
                ],
            }

        if action == "error":
            return {"messages": [AIMessage(content="Workflow stopped due to errors.")]}

        return {"messages": [HumanMessage(content=f"Unknown action: {action}")]}

    except Exception as e:
        print(f"❌ Executor error: {e}")
        return {"next_action": "error", "messages": [AIMessage(content=f"Execution error: {str(e)}")]}


# --------- DEPLOYMENT NODE ---------
def deployment_node(state: GitOpsState):
    print("\n🚀 DEPLOYER NODE")

    try:
        branch = state["branch_name"]
        title = state.get("commit_message", "Automated Update")

        create_pull_request.invoke({"branch_name": branch, "title": title})
        merge_pull_request.invoke({"branch_name": branch})

        return {"messages": [AIMessage(content="✅ Deployment Complete. PR merged.")]}

    except Exception as e:
        print(f"❌ Deployment error: {e}")
        return {"messages": [AIMessage(content=f"Deployment failed: {str(e)}")]}


# --------- ROUTING ---------
def route_planner(state: GitOpsState):
    action = state.get("next_action")
    if action == "retry":
        return "planner"
    if action == "error":
        return END
    if action == "deploy":
        return "deployer"
    return "executor"


def route_executor(state: GitOpsState):
    action = state.get("next_action")
    if action == "await_approval":
        # pause so user can check preview and respond
        return END
    if action == "edit":
        # normal flow won't hit this now, but keep for safety
        return "deployer"
    if action in ["list", "read"]:
        return "planner"
    if action == "error":
        return END
    return "planner"


# --------- GRAPH BUILD ---------
workflow = StateGraph(GitOpsState)
workflow.add_node("planner", planner_node)
workflow.add_node("executor", executor_node)
workflow.add_node("deployer", deployment_node)

workflow.add_edge(START, "planner")
workflow.add_conditional_edges("planner", route_planner, {"planner": "planner", "executor": "executor", "deployer": "deployer", END: END})
workflow.add_conditional_edges("executor", route_executor, {"planner": "planner", "deployer": "deployer", END: END})
workflow.add_edge("deployer", END)

memory = MemorySaver()
graph = workflow.compile(checkpointer=memory)

