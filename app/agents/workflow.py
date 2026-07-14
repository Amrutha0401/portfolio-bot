"""LangGraph agent: planner -> repo_query / field_edit -> approval (interrupt) -> deployer.

Compared to the previous design, three things change the reliability story:

1. The planner's output is bound to `AgentDecision` via `with_structured_output`,
   so a malformed or wrongly-typed value can never silently reach a file write
   (see app.models.plans).
2. Edits are field-path edits against a JSON content manifest
   (app.agents.content_editor), not free-text find/replace against JSX.
3. Human approval uses LangGraph's native `interrupt()` / `Command(resume=...)`
   instead of ending the graph and replaying a fresh message.
"""

from __future__ import annotations

import json
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

from app.agents.tools import (
    apply_content_edit,
    create_pull_request,
    list_repository_files,
    merge_pull_request,
    read_file_content,
)
from app.core.config import get_settings
from app.core.prompts import load_prompt
from app.core.vercel import find_deployment_for_branch
from app.models.plans import AgentDecision

_MANIFEST_PATH = "src/content/content-manifest.json"


class GitOpsState(TypedDict, total=False):
    """Graph state threaded through every node."""

    messages: Annotated[list[BaseMessage], add_messages]
    next_action: (
        Literal["list", "read", "plan_edit", "answer", "await_approval", "deploy", "cancel"] | None
    )
    decision: AgentDecision | None
    manifest_text: str | None
    repo_structure: str | None
    file_content: str | None
    preview_url: str | None


def _get_llm() -> ChatNVIDIA:
    """Build the planner LLM, bound to structured output."""
    settings = get_settings()
    return ChatNVIDIA(
        model=settings.nvidia_model,
        api_key=settings.nvidia_api_key,
        temperature=0,
        timeout=60,
    )


@retry(reraise=True, stop=stop_after_attempt(2), wait=wait_exponential(multiplier=1, min=1, max=5))
def _invoke_planner_llm(prompt: str, messages: list[BaseMessage]) -> Any:  # noqa: ANN401
    """Call the planner LLM with structured output, retrying once on a transient failure.

    Returns `Any`: `with_structured_output` can hand back the bound Pydantic
    model, a plain dict, or another `BaseModel` depending on how the
    underlying provider's tool-calling response parses - the `isinstance`
    check in `planner_node` is what actually narrows this to `AgentDecision`.
    """
    llm = _get_llm().with_structured_output(AgentDecision)
    return llm.invoke([SystemMessage(content=prompt), *messages])


def planner_node(state: GitOpsState) -> dict[str, object]:
    """Decide the next action: browse the repo, plan an edit, or answer directly."""
    manifest_text = state.get("manifest_text") or read_file_content.invoke(
        {"file_path": _MANIFEST_PATH}
    )

    prompt = load_prompt("planner_system").format(
        manifest_fields=manifest_text,
        repo_structure=state.get("repo_structure") or "(not fetched yet)",
        file_content=(state.get("file_content") or "(not fetched yet)")[:4000],
    )

    try:
        decision = _invoke_planner_llm(prompt, state["messages"])
    except Exception as exc:
        logger.error("Planner LLM call failed", error=str(exc))
        return {
            "messages": [AIMessage(content=f"The planning model is unavailable right now: {exc}")]
        }
    if not isinstance(decision, AgentDecision):
        logger.error("Planner returned a non-conforming decision", decision=decision)
        return {
            "messages": [AIMessage(content="I couldn't produce a valid plan, please rephrase.")]
        }

    logger.info("Planner decision", next_action=decision.next_action)
    update: dict[str, object] = {
        "next_action": decision.next_action,
        "decision": decision,
        "manifest_text": manifest_text,
    }
    if decision.next_action == "answer":
        update["messages"] = [AIMessage(content=decision.direct_answer or "(no answer provided)")]
    return update


def repo_query_node(state: GitOpsState) -> dict[str, object]:
    """Execute a 'list' or 'read' repo query the planner requested for extra context."""
    decision = state["decision"]
    if decision is None or decision.repo_query is None:
        logger.error("Planner set next_action to list/read without a repo_query payload")
        return {
            "next_action": "answer",
            "messages": [
                AIMessage(content="I couldn't figure out what to look up, please rephrase.")
            ],
        }

    query = decision.repo_query
    if query.action == "list":
        result = list_repository_files.invoke({"directory": query.target_path})
        return {"repo_structure": result, "messages": [HumanMessage(content="Listed files.")]}

    result = read_file_content.invoke({"file_path": query.target_path})
    return {"file_content": result, "messages": [HumanMessage(content="Read file.")]}


async def field_edit_node(state: GitOpsState) -> dict[str, object]:
    """Apply the planner's edit plan and prepare a preview for human approval.

    Raises:
        ValueError: If the planner set next_action='plan_edit' without an edit_plan
            payload - routing this through to approval_node would prompt the human
            to approve a nonexistent change, so this must surface as a hard error.
    """
    decision = state["decision"]
    if decision is None or decision.edit_plan is None:
        raise ValueError("Planner set next_action to plan_edit without an edit_plan payload")
    plan = decision.edit_plan

    raw_result = apply_content_edit.invoke(
        {
            "target_field": plan.target_field,
            "new_value": plan.new_value,
            "branch_name": plan.branch_name,
            "commit_message": plan.commit_message,
        }
    )
    result: dict[str, str] = json.loads(raw_result)
    if result["status"] != "ok":
        return {
            "next_action": "answer",
            "messages": [AIMessage(content=result["message"])],
        }

    settings = get_settings()
    preview_url = f"pending build for branch '{plan.branch_name}' (checking Vercel...)"
    if settings.vercel_api_token and settings.vercel_project_id:
        deployment = await find_deployment_for_branch(
            plan.branch_name,
            settings.vercel_project_id,
            settings.vercel_team_id,
            settings.vercel_api_token,
            commit_sha=result["commit_sha"],
        )
        if deployment is not None:
            preview_url = deployment.url

    return {
        "next_action": "await_approval",
        "preview_url": preview_url,
        "messages": [AIMessage(content=f"{result['message']}\nPreview: {preview_url}")],
    }


def approval_node(state: GitOpsState) -> dict[str, object]:
    """Pause for human approval via LangGraph's native interrupt, then route on the resume value."""
    pending_decision = state.get("decision")
    edit_plan = pending_decision.edit_plan if pending_decision is not None else None

    resume_value = interrupt(
        {
            "question": "Approve this change?",
            "preview_url": state.get("preview_url"),
            "edit_plan": edit_plan.model_dump() if edit_plan is not None else None,
        }
    )
    approved = str(resume_value).strip().lower() in {"yes", "true", "approve"}
    if approved:
        return {"next_action": "deploy"}
    return {
        "next_action": "cancel",
        "messages": [
            AIMessage(content="Change rejected - no PR was opened, nothing was deployed.")
        ],
    }


def deployer_node(state: GitOpsState) -> dict[str, object]:
    """Open and merge the pull request for the approved change.

    Raises:
        ValueError: If reached without a prior edit_plan in state - this should be
            structurally impossible given the graph's edges, but fail loudly rather
            than merging an undefined change if it ever happens.
    """
    decision = state["decision"]
    if decision is None or decision.edit_plan is None:
        raise ValueError("Reached deployer_node without an edit_plan in state")
    plan = decision.edit_plan

    pr_result = create_pull_request.invoke(
        {"branch_name": plan.branch_name, "title": plan.commit_message, "body": plan.reasoning}
    )
    merge_result = merge_pull_request.invoke({"branch_name": plan.branch_name})
    return {"messages": [AIMessage(content=f"Deployed.\n{pr_result}\n{merge_result}")]}


def route_planner(state: GitOpsState) -> str:
    """Route after the planner: browse, edit, or answer directly."""
    next_action = state.get("next_action")
    if next_action in ("list", "read"):
        return "repo_query"
    if next_action == "plan_edit":
        return "field_edit"
    return END


def route_after_approval(state: GitOpsState) -> str:
    """Route after a human approval decision: deploy or stop."""
    return "deployer" if state.get("next_action") == "deploy" else END


graph_builder = StateGraph(GitOpsState)
graph_builder.add_node("planner", planner_node)
graph_builder.add_node("repo_query", repo_query_node)
graph_builder.add_node("field_edit", field_edit_node)
graph_builder.add_node("approval", approval_node)
graph_builder.add_node("deployer", deployer_node)

graph_builder.add_edge(START, "planner")
graph_builder.add_conditional_edges(
    "planner", route_planner, {"repo_query": "repo_query", "field_edit": "field_edit", END: END}
)
graph_builder.add_edge("repo_query", "planner")
graph_builder.add_edge("field_edit", "approval")
graph_builder.add_conditional_edges(
    "approval", route_after_approval, {"deployer": "deployer", END: END}
)
graph_builder.add_edge("deployer", END)

graph = graph_builder.compile(checkpointer=InMemorySaver())

__all__ = ["GitOpsState", "graph"]
