"""LangGraph dynamic content agent.

Flow:  planner -> {repo_query -> planner | prepare_edit | answer(END)}
       prepare_edit -> {clarify -> planner | apply_edit}
       apply_edit -> approval -> {deployer | END}

Reliability rests on a division of labour: the LLM does language understanding
(pick an operation/section, extract the slots the user actually gave) while
CODE does everything that must be exact — completeness (`missing_required`),
type/format validation (`content_editor`), and the two human pause points
(`clarify` and `approval`, both LangGraph `interrupt()`). The planner's output
is bound to `AgentDecision`, so a malformed or wrongly-typed value can never
reach a file write.
"""

from __future__ import annotations

import base64
import hashlib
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

from app.agents.code_editor import apply_code_edit
from app.agents.content_editor import (
    ContentSchema,
    add_item,
    append_string,
    edit_item,
    load_schema,
    missing_required,
    remove_item,
    set_json_path,
    set_scalar,
    template_of,
)
from app.agents.context_builder import build_planner_context
from app.agents.tools import (
    CONTENT_PATH,
    SCHEMA_PATH,
    commit_code_file,
    commit_site_content,
    create_pull_request,
    list_repository_files,
    merge_pull_request,
    read_file_content,
    upload_asset_and_point,
)
from app.core.config import get_settings
from app.core.prompts import load_prompt
from app.core.vercel import find_deployment_for_branch, wait_for_build_result
from app.models.plans import AgentDecision, EditPlan

_CLARIFY_ROUND_CAP = 4
_QUERY_ROUND_CAP = 3  # max list/read lookups before the planner must act or answer

NextAction = Literal[
    "list",
    "read",
    "propose_edit",
    "answer",
    "await_clarify",
    "do_edit",
    "await_approval",
    "deploy",
    "cancel",
]


class GitOpsState(TypedDict, total=False):
    """Graph state threaded through every node."""

    messages: Annotated[list[BaseMessage], add_messages]
    next_action: NextAction | None
    decision: AgentDecision | None
    schema_text: str | None
    content_json: str | None
    repo_structure: str | None
    file_content: str | None
    query_rounds: int
    preview_url: str | None
    attachment: dict[str, str] | None
    # in-progress edit (slot-filling) state
    pending_operation: str | None
    pending_collection_path: str | None
    pending_target: str | None
    pending_item: dict[str, str] | None
    missing_required: list[str] | None
    clarify_question: str | None
    clarify_rounds: int


def _get_llm() -> ChatNVIDIA:
    """Build the planner LLM.

    `max_tokens` is raised well above the default (1024) because an `edit_code`
    proposal must fit a multi-line old_string + new_string in one structured
    response; at the default it truncates and `with_structured_output` returns
    None.
    """
    settings = get_settings()
    return ChatNVIDIA(
        model=settings.nvidia_model,
        api_key=settings.nvidia_api_key,
        temperature=0,
        timeout=90,
        max_tokens=8192,
    )


@retry(reraise=True, stop=stop_after_attempt(2), wait=wait_exponential(multiplier=1, min=1, max=5))
def _invoke_planner_llm(prompt: str, messages: list[BaseMessage]) -> Any:  # noqa: ANN401
    """Call the planner LLM with structured output, retrying once on a transient failure.

    Returns `Any`: `with_structured_output` may hand back the bound model, a dict,
    or another BaseModel depending on the provider's parse; the `isinstance` check
    in `planner_node` narrows it to `AgentDecision`.
    """
    llm = _get_llm().with_structured_output(AgentDecision)
    return llm.invoke([SystemMessage(content=prompt), *messages])


def _answer(text: str, **extra: Any) -> dict[str, Any]:  # noqa: ANN401 - state update
    """Terminal answer update that also clears any in-progress edit."""
    return {
        "next_action": "answer",
        "messages": [AIMessage(content=text)],
        "pending_operation": None,
        "pending_item": None,
        "missing_required": None,
        "clarify_question": None,
        **extra,
    }


# ============================================================
# planner
# ============================================================
def planner_node(state: GitOpsState) -> dict[str, Any]:
    """Decide the next action from the curated context; extract slots for edits."""
    schema_text = state.get("schema_text") or read_file_content.invoke({"file_path": SCHEMA_PATH})
    content_json = state.get("content_json") or read_file_content.invoke(
        {"file_path": CONTENT_PATH}
    )
    try:
        schema = load_schema(schema_text)
    except Exception as exc:  # degrade with a message rather than a 500
        logger.error("Failed to load content schema", error=str(exc))
        return {"messages": [AIMessage(content="I couldn't load the content schema.")]}

    context = build_planner_context(schema, content_json, dict(state))
    prompt = load_prompt("planner_system").format(**context)

    try:
        decision = _invoke_planner_llm(prompt, state["messages"])
    except Exception as exc:  # surfaced to the user
        logger.error("Planner LLM call failed", error=str(exc))
        return {"messages": [AIMessage(content=f"The planning model is unavailable: {exc}")]}
    if not isinstance(decision, AgentDecision):
        logger.error("Planner returned a non-conforming decision", decision=decision)
        return {
            "messages": [AIMessage(content="I couldn't produce a valid plan, please rephrase.")]
        }

    # Bound the browse loop: if it keeps listing/reading instead of acting, stop.
    querying = decision.next_action in ("list", "read")
    if querying and state.get("query_rounds", 0) >= _QUERY_ROUND_CAP:
        logger.warning("Repo-query loop cap hit", query_rounds=state.get("query_rounds"))
        return _answer(
            "I looked around but couldn't pin this down — tell me more specifically what to "
            "change (for a design tweak, name the element, e.g. 'the Resume button')."
        )

    logger.info("Planner decision", next_action=decision.next_action)
    update: dict[str, Any] = {
        "next_action": decision.next_action,
        "decision": decision,
        "schema_text": schema_text,
        "content_json": content_json,
    }
    if decision.next_action == "answer":
        update["messages"] = [AIMessage(content=decision.direct_answer or "(no answer provided)")]
    return update


# ============================================================
# repo_query
# ============================================================
def repo_query_node(state: GitOpsState) -> dict[str, Any]:
    """Execute a 'list' or 'read' repo query the planner requested for extra context."""
    decision = state.get("decision")
    if decision is None or decision.repo_query is None:
        return _answer("I couldn't figure out what to look up, please rephrase.")
    query = decision.repo_query
    rounds = state.get("query_rounds", 0) + 1
    if query.action == "list":
        result = list_repository_files.invoke({"directory": query.target_path})
        return {
            "repo_structure": result,
            "query_rounds": rounds,
            "messages": [HumanMessage(content="Listed files.")],
        }
    result = read_file_content.invoke({"file_path": query.target_path})
    return {
        "file_content": result,
        "query_rounds": rounds,
        "messages": [HumanMessage(content="Read file.")],
    }


# ============================================================
# prepare_edit  (code decides: enough info -> edit, else -> clarify)
# ============================================================
def _clarify(
    state: GitOpsState,
    plan: EditPlan,
    question: str,
    item: dict[str, str],
    missing: list[str],
    target: str,
) -> dict[str, Any]:
    """Build the state update that pauses to ask the user, or gives up past the round cap.

    Args:
        state: Current graph state (read for the running clarify-round count).
        plan: The edit being assembled.
        question: The batched question to show the user.
        item: Slots collected so far, carried across the pause.
        missing: Names of the still-missing required slots.
        target: The collection/field/asset the edit targets (for display).

    Returns:
        A state update routing to the clarify node, or a terminal answer if the
        clarify-round cap has been exceeded.
    """
    rounds = state.get("clarify_rounds", 0) + 1
    if rounds > _CLARIFY_ROUND_CAP:
        return _answer(
            f"I still don't have enough details ({', '.join(missing) or 'the required info'}). "
            "Let's start over when you're ready."
        )
    return {
        "next_action": "await_clarify",
        "clarify_question": question,
        "pending_operation": plan.operation,
        "pending_collection_path": plan.collection_path,
        "pending_target": target,
        "pending_item": item,
        "missing_required": missing,
        "clarify_rounds": rounds,
    }


def prepare_edit_node(state: GitOpsState) -> dict[str, Any]:
    """Validate the proposed edit and route to clarify (incomplete) or apply (complete)."""
    decision = state.get("decision")
    if decision is None or decision.edit_plan is None:
        return _answer("I couldn't turn that into an edit, please rephrase.")
    plan = decision.edit_plan
    schema = load_schema(state["schema_text"] or "{}")
    merged = {**(state.get("pending_item") or {}), **(plan.item or {})}

    op = plan.operation
    try:
        if op in ("add_item", "edit_item"):
            collection = schema.collection(template_of(plan.collection_path or ""))
            if collection is None:
                return _answer(f"'{plan.collection_path}' isn't a section I can edit.")
            if op == "add_item":
                missing = missing_required(collection, merged)
                if missing:
                    q = f"To add a {collection.itemName}, I still need: {', '.join(missing)}."
                    return _clarify(state, plan, q, merged, missing, plan.collection_path or "")
            else:  # edit_item
                if not plan.item_identifier:
                    q = f"Which {collection.itemName} should I edit (by {collection.identifyBy})?"
                    return _clarify(
                        state, plan, q, merged, [collection.identifyBy], plan.collection_path or ""
                    )
                if not merged:
                    q = f"What should I change about that {collection.itemName}?"
                    return _clarify(
                        state, plan, q, merged, ["fields to change"], plan.collection_path or ""
                    )
        elif op == "remove_item":
            collection = schema.collection(template_of(plan.collection_path or ""))
            if collection is None:
                return _answer(f"'{plan.collection_path}' isn't a section I can edit.")
            if not plan.item_identifier:
                q = f"Which {collection.itemName} should I remove (by {collection.identifyBy})?"
                return _clarify(
                    state, plan, q, merged, [collection.identifyBy], plan.collection_path or ""
                )
        elif op == "set":
            if not plan.target_field:
                return _answer("I couldn't tell which field to set.")
            if not plan.value:
                q = f"What should I set {plan.target_field} to?"
                return _clarify(state, plan, q, merged, [plan.target_field], plan.target_field)
        elif op == "append_string":
            if not plan.array_path:
                return _answer("I couldn't tell which list to add to.")
            if not plan.value:
                q = f"What should I add to {plan.array_path}?"
                return _clarify(state, plan, q, merged, [plan.array_path], plan.array_path)
        elif op == "set_asset":
            if plan.asset_field is None or schema.asset(plan.asset_field) is None:
                return _answer("I couldn't tell which asset to update.")
            if not state.get("attachment"):
                asset = schema.asset(plan.asset_field)
                q = f"Please attach the {asset.kind if asset else 'file'} to use, then resend."
                return _clarify(state, plan, q, merged, ["an attached file"], plan.asset_field)
        elif op == "edit_code":
            if plan.file_path is None or schema.code_file(plan.file_path) is None:
                return _answer(
                    "I can only edit these design/code files: "
                    f"{', '.join(c.path for c in schema.codeFiles) or '(none configured)'}."
                )
            if not plan.old_string or not plan.new_string:
                q = f"What exactly should change in {plan.file_path}? Describe the design change."
                return _clarify(state, plan, q, merged, ["the change to make"], plan.file_path)
    except ValueError as exc:
        return _answer(f"That edit isn't valid: {exc}")

    # Complete -> carry the merged item forward and apply.
    return {"next_action": "do_edit", "pending_item": merged, "clarify_rounds": 0}


# ============================================================
# clarify  (human pause #1)
# ============================================================
def clarify_node(state: GitOpsState) -> dict[str, Any]:
    """Ask the user (batched) for the missing required info, then resume into the planner."""
    answer = interrupt(
        {
            "question": state.get("clarify_question") or "Could you give me more detail?",
            "operation": state.get("pending_operation"),
            "collected": state.get("pending_item"),
            "missing": state.get("missing_required"),
        }
    )
    return {"messages": [HumanMessage(content=str(answer))]}


# ============================================================
# apply_edit  (dispatch operation -> new JSON -> commit -> preview)
# ============================================================
def _asset_filename(asset_field: str, raw: bytes, ext: str) -> tuple[str, str]:
    """Return (repo_path_under_store, public_url) using a content hash to defeat caching."""
    base = asset_field.split(".")[-1].removesuffix("Url")
    digest = hashlib.sha256(raw).hexdigest()[:8]
    filename = f"{base}-{digest}{ext}"
    return filename, f"/{filename}"


def _summarize(plan: EditPlan, item: dict[str, str]) -> str:
    """Render a one-line, human-readable description of the edit for the approval prompt."""
    op = plan.operation
    if op == "set":
        return f"Set {plan.target_field} to '{plan.value}'."
    if op == "add_item":
        return f"Add a new item to {plan.collection_path}: {json.dumps(item, ensure_ascii=False)}"
    if op == "edit_item":
        changes = json.dumps(item, ensure_ascii=False)
        return f"Edit '{plan.item_identifier}' in {plan.collection_path}: {changes}"
    if op == "remove_item":
        return f"REMOVE '{plan.item_identifier}' from {plan.collection_path} (this deletes it)."
    if op == "append_string":
        return f"Add '{plan.value}' to {plan.array_path}."
    if op == "set_asset":
        return f"Point {plan.asset_field} at the uploaded file."
    if op == "edit_code":
        return f"Edit code in {plan.file_path} (design/layout change)."
    return "Apply the requested change."


def _compute_content_change(
    schema: ContentSchema, content: str, plan: EditPlan, item: dict[str, str]
) -> str:
    """Produce the new site-content.json body for a non-asset operation."""
    if plan.operation == "set":
        return set_scalar(content, schema, plan.target_field or "", plan.value or "")
    if plan.operation == "add_item":
        return add_item(content, schema, plan.collection_path or "", item)
    if plan.operation == "edit_item":
        return edit_item(
            content, schema, plan.collection_path or "", plan.item_identifier or "", item
        )
    if plan.operation == "remove_item":
        return remove_item(content, schema, plan.collection_path or "", plan.item_identifier or "")
    if plan.operation == "append_string":
        return append_string(content, schema, plan.array_path or "", plan.value or "")
    raise ValueError(f"Unsupported content operation: {plan.operation}")


async def _resolve_preview(branch_name: str, commit_sha: str) -> str:
    """Get the fresh preview URL for this commit (quick lookup; content lane)."""
    settings = get_settings()
    if not (settings.vercel_api_token and settings.vercel_project_id):
        return f"pending build for branch '{branch_name}'"
    deployment = await find_deployment_for_branch(
        branch_name,
        settings.vercel_project_id,
        settings.vercel_team_id,
        settings.vercel_api_token,
        commit_sha=commit_sha,
    )
    return deployment.url if deployment else f"pending build for branch '{branch_name}'"


async def apply_edit_node(state: GitOpsState) -> dict[str, Any]:
    """Apply the (now complete) edit, commit it, and prepare a preview for approval."""
    decision = state.get("decision")
    if decision is None or decision.edit_plan is None:
        return _answer("Lost track of the edit, please try again.")
    plan = decision.edit_plan
    schema = load_schema(state["schema_text"] or "{}")
    content = state["content_json"] or "{}"
    item = state.get("pending_item") or {}

    try:
        if plan.operation == "set_asset":
            result_raw = _commit_asset(state, schema, content, plan)
        elif plan.operation == "edit_code":
            result_raw = _commit_code_edit(plan)
        else:
            new_json = _compute_content_change(schema, content, plan, item)
            result_raw = commit_site_content.invoke(
                {
                    "new_content": new_json,
                    "branch_name": plan.branch_name,
                    "commit_message": plan.commit_message,
                }
            )
    except ValueError as exc:
        return _answer(f"That edit isn't valid: {exc}")

    result: dict[str, str] = json.loads(result_raw)
    if result["status"] != "ok":
        return _answer(result["message"])

    # The code lane gets a build-check: a design edit can fail to compile, and
    # Vercel's build is the signal. A failed build never reaches approval.
    if plan.operation == "edit_code":
        build_error = await _check_code_build(plan.branch_name, result["commit_sha"])
        if build_error is not None:
            return _answer(build_error)

    preview_url = await _resolve_preview(plan.branch_name, result["commit_sha"])
    summary = _summarize(plan, item)
    return {
        "next_action": "await_approval",
        "preview_url": preview_url,
        "pending_operation": None,
        "pending_item": None,
        "missing_required": None,
        "clarify_question": None,
        "messages": [AIMessage(content=f"{summary}\nPreview: {preview_url}")],
    }


def _commit_code_edit(plan: EditPlan) -> str:
    """Read the target file, apply the single anchored edit, and commit it.

    Raises:
        ValueError: If the file can't be read, or `old_string` doesn't match
            exactly once (surfaced to the user as a clear, non-fatal message).
    """
    file_path = plan.file_path or ""
    current = str(read_file_content.invoke({"file_path": file_path}))
    if current.startswith("Error"):
        raise ValueError(f"couldn't read {file_path}")
    new_content = apply_code_edit(current, plan.old_string or "", plan.new_string or "")
    return str(
        commit_code_file.invoke(
            {
                "file_path": file_path,
                "new_content": new_content,
                "branch_name": plan.branch_name,
                "commit_message": plan.commit_message,
            }
        )
    )


async def _check_code_build(branch_name: str, commit_sha: str) -> str | None:
    """Wait for the code edit's build; return an error message if it failed, else None."""
    settings = get_settings()
    if not (settings.vercel_api_token and settings.vercel_project_id):
        return None
    deployment = await wait_for_build_result(
        branch_name,
        settings.vercel_project_id,
        settings.vercel_team_id,
        settings.vercel_api_token,
        commit_sha,
    )
    if deployment is not None and deployment.state == "ERROR":
        return (
            "That code change broke the Vercel build, so I won't deploy it. "
            f"Failed preview: {deployment.url}. Try describing the change differently."
        )
    return None


def _commit_asset(state: GitOpsState, schema: ContentSchema, content: str, plan: EditPlan) -> str:
    """Upload the attached binary + repoint the asset field; returns the tool's JSON result."""
    attachment = state.get("attachment") or {}
    asset = schema.asset(plan.asset_field or "")
    if asset is None:
        raise ValueError("unknown asset field")
    name = str(attachment.get("name", ""))
    ext = "." + name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if ext not in asset.extensions:
        allowed = ", ".join(asset.extensions)
        raise ValueError(f"file type '{ext or name}' is not allowed for {asset.field} ({allowed})")
    raw = base64.b64decode(str(attachment.get("content", "")))
    filename, public_url = _asset_filename(asset.field, raw, ext)
    new_json = set_json_path(content, asset.field, public_url)
    return str(
        upload_asset_and_point.invoke(
            {
                "asset_repo_path": f"{asset.storeDir}/{filename}",
                "asset_content_b64": str(attachment.get("content", "")),
                "updated_content_json": new_json,
                "branch_name": plan.branch_name,
                "commit_message": plan.commit_message,
            }
        )
    )


# ============================================================
# approval (human pause #2) + deployer
# ============================================================
def approval_node(state: GitOpsState) -> dict[str, Any]:
    """Pause for approval, then route to deploy or cancel on the resume value."""
    decision = state.get("decision")
    edit_plan = decision.edit_plan if decision is not None else None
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
            AIMessage(content="Change rejected — no PR was opened, nothing was deployed.")
        ],
    }


def deployer_node(state: GitOpsState) -> dict[str, Any]:
    """Open and merge the pull request for the approved change."""
    decision = state.get("decision")
    if decision is None or decision.edit_plan is None:
        return _answer("Lost track of the edit, nothing was deployed.")
    plan = decision.edit_plan
    pr_result = create_pull_request.invoke(
        {"branch_name": plan.branch_name, "title": plan.commit_message, "body": plan.reasoning}
    )
    merge_result = merge_pull_request.invoke({"branch_name": plan.branch_name})
    return {"messages": [AIMessage(content=f"Deployed.\n{pr_result}\n{merge_result}")]}


# ============================================================
# routing
# ============================================================
def route_planner(state: GitOpsState) -> str:
    next_action = state.get("next_action")
    if next_action in ("list", "read"):
        return "repo_query"
    if next_action == "propose_edit":
        return "prepare_edit"
    return END


def route_prepare(state: GitOpsState) -> str:
    next_action = state.get("next_action")
    if next_action == "await_clarify":
        return "clarify"
    if next_action == "do_edit":
        return "apply_edit"
    return END


def route_after_approval(state: GitOpsState) -> str:
    return "deployer" if state.get("next_action") == "deploy" else END


graph_builder = StateGraph(GitOpsState)
graph_builder.add_node("planner", planner_node)
graph_builder.add_node("repo_query", repo_query_node)
graph_builder.add_node("prepare_edit", prepare_edit_node)
graph_builder.add_node("clarify", clarify_node)
graph_builder.add_node("apply_edit", apply_edit_node)
graph_builder.add_node("approval", approval_node)
graph_builder.add_node("deployer", deployer_node)

graph_builder.add_edge(START, "planner")
graph_builder.add_conditional_edges(
    "planner",
    route_planner,
    {"repo_query": "repo_query", "prepare_edit": "prepare_edit", END: END},
)
graph_builder.add_edge("repo_query", "planner")
graph_builder.add_conditional_edges(
    "prepare_edit", route_prepare, {"clarify": "clarify", "apply_edit": "apply_edit", END: END}
)
graph_builder.add_edge("clarify", "planner")
graph_builder.add_edge("apply_edit", "approval")
graph_builder.add_conditional_edges(
    "approval", route_after_approval, {"deployer": "deployer", END: END}
)
graph_builder.add_edge("deployer", END)

graph = graph_builder.compile(checkpointer=InMemorySaver())

__all__ = ["GitOpsState", "graph"]
