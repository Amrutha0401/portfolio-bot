import json
import operator
import re
from typing import Annotated, TypedDict, List, Optional

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, BaseMessage, AIMessage
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from app.core.config import settings
from app.agents.tools import (
    read_file_content,
    list_repository_files,
    replace_code_in_branch,
    create_pull_request,
    merge_pull_request,
)


# ============================ STATE ===============================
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
    retry_count: Annotated[int, operator.add]


# ============================ MODEL ===============================
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=settings.GROQ_API_KEY,
    temperature=0
)


# ============================ PROMPT ==============================
PLANNER_SYS = """
You are a GitOps Planner. Respond ONLY with valid JSON.

RULES:
- Never modify labels, only modify their values.
- Always read file before planning an edit.
- Ensure JSON is valid.
- Always include next_action.

FORMATS:

To list:
{"next_action": "list", "target_file": "src/app"}

To read:
{"next_action": "read", "target_file": "src/app/page.tsx"}

To edit:
{
 "next_action": "edit",
 "target_file": "src/app/page.tsx",
 "branch_name": "update-cgpa",
 "commit_message": "Update CGPA",
 "find_text": "CGPA: 8.71",
 "replace_text": "CGPA: 9.0"
}
"""


def extract_json(raw: str):
    raw = raw.strip()
    raw = re.sub(r"```json|```", "", raw).strip()

    try:
        return json.loads(raw)
    except:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            return json.loads(match.group(0))
    raise ValueError("Invalid JSON from LLM")


# ============================ PLANNER =============================
def planner_node(state: GitOpsState):
    msgs = state["messages"]
    last = msgs[-1] if msgs else None

    # Handle YES/NO
    if isinstance(last, HumanMessage):
        low = last.content.strip().lower()
        if low.startswith("yes"):
            return {"next_action": "deploy"}
        if low.startswith("no"):
            return {"next_action": "retry"}

    repo_structure = state.get("repo_structure", "")
    file_content = state.get("file_content", "")

    prompt = PLANNER_SYS.replace("{repo_structure}", repo_structure) \
                        .replace("{file_content}", file_content[:2000])

    response = llm.invoke([SystemMessage(content=prompt)] + msgs)

    try:
        plan = extract_json(response.content)
    except:
        return {
            "next_action": "retry",
            "messages": [HumanMessage(content="Invalid JSON. Try again.")]
        }

    return plan


# ============================ EXECUTOR ============================
def executor_node(state: GitOpsState):
    action = state.get("next_action")

    if action == "list":
        out = list_repository_files.invoke(state["target_file"])
        return {
            "repo_structure": out,
            "messages": [HumanMessage(content="Listed files.")]
        }

    if action == "read":
        out = read_file_content.invoke(state["target_file"])
        return {
            "file_content": out,
            "messages": [HumanMessage(content="Read file.")]
        }

    if action == "edit":
        branch = state["branch_name"]
        file_path = state["target_file"]

        res = replace_code_in_branch.invoke({
            "file_path": file_path,
            "find_text": state["find_text"],
            "replace_with": state["replace_text"],
            "branch_name": branch,
            "commit_message": state["commit_message"]
        })

        project = "amrutha-p"
        preview = f"https://{project}-git-{branch}-amrutha0401s-projects.vercel.app"

        return {
            "next_action": "await_approval",
            "preview_url": preview,
            "messages": [
                AIMessage(content=f"Preview ready: {preview}")
            ]
        }

    if action == "deploy":
        return None  # go to deployer

    return {"messages": [AIMessage(content="Unknown action")]}


# ============================ DEPLOYER =============================
def deployer_node(state: GitOpsState):
    branch = state["branch_name"]
    title = state.get("commit_message", "Automated Update")

    pr = create_pull_request.invoke({
        "branch_name": branch,
        "title": title,
        "body": "Automated update."
    })

    merge = merge_pull_request.invoke({"branch_name": branch})

    return {"messages": [
        AIMessage(content=f"Deployment complete:\nPR: {pr}\nMERGE: {merge}")
    ]}


# ============================ ROUTING =============================
def route_planner(state):
    nxt = state.get("next_action")
    if nxt == "retry":
        return "planner"
    if nxt == "deploy":
        return "deployer"
    if nxt in ["list", "read", "edit"]:
        return "executor"
    return "executor"


def route_executor(state):
    nxt = state.get("next_action")
    if nxt == "await_approval":
        return END
    if nxt == "deploy":
        return "deployer"
    return "planner"


# ============================ GRAPH =============================
workflow = StateGraph(GitOpsState)

workflow.add_node("planner", planner_node)
workflow.add_node("executor", executor_node)
workflow.add_node("deployer", deployer_node)

workflow.add_edge(START, "planner")
workflow.add_conditional_edges("planner", route_planner,
                               {"planner": "planner", "executor": "executor",
                                "deployer": "deployer", END: END})
workflow.add_conditional_edges("executor", route_executor,
                               {"planner": "planner", "deployer": "deployer",
                                END: END})
workflow.add_edge("deployer", END)

graph = workflow.compile(checkpointer=MemorySaver())

