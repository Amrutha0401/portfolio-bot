"""Full graph runs with the LLM, GitHub, and Vercel calls mocked.

Exercises the Phase-2 flow: a fully-specified edit goes straight to approval; an
under-specified add pauses to clarify (batched), resumes, then proceeds; remove
and reject paths behave; and set_asset asks for a file when none is attached.
"""

from __future__ import annotations

import base64
import json
from typing import Any
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

from app.agents import workflow
from app.agents.tools import SCHEMA_PATH
from app.models.plans import AgentDecision, EditPlan

_BASE: dict[str, Any] = {"reasoning": "r", "branch_name": "edit-branch", "commit_message": "Edit"}
_OK_COMMIT = json.dumps({"status": "ok", "message": "committed", "commit_sha": "abc12345"})


class _Script:
    """A stand-in for the structured LLM: returns preset decisions in order."""

    def __init__(self) -> None:
        self.decisions: list[AgentDecision] = []

    def __call__(self, *_a: Any, **_k: Any) -> AgentDecision:
        return self.decisions.pop(0)


@pytest.fixture
def thread_config() -> RunnableConfig:
    return RunnableConfig(configurable={"thread_id": "test-thread"})


@pytest.fixture(autouse=True)
def _mock_llm(monkeypatch: pytest.MonkeyPatch) -> _Script:
    script = _Script()
    structured = MagicMock()
    structured.invoke.side_effect = script
    llm = MagicMock()
    llm.with_structured_output.return_value = structured
    monkeypatch.setattr(workflow, "_get_llm", lambda: llm)
    return script


@pytest.fixture(autouse=True)
def _mock_reads(
    monkeypatch: pytest.MonkeyPatch, sample_schema_json: str, sample_full_content_json: str
) -> None:
    fake = MagicMock()
    fake.invoke.side_effect = lambda arg: (
        sample_schema_json if arg["file_path"] == SCHEMA_PATH else sample_full_content_json
    )
    monkeypatch.setattr(workflow, "read_file_content", fake)


@pytest.fixture(autouse=True)
def _mock_no_vercel(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = workflow.get_settings()
    monkeypatch.setattr(settings, "vercel_api_token", "")
    monkeypatch.setattr(settings, "vercel_project_id", "")


@pytest.fixture
def commit(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    fake = MagicMock(invoke=MagicMock(return_value=_OK_COMMIT))
    monkeypatch.setattr(workflow, "commit_site_content", fake)
    return fake


@pytest.fixture
def pr_tools(monkeypatch: pytest.MonkeyPatch) -> tuple[MagicMock, MagicMock]:
    create = MagicMock(invoke=MagicMock(return_value="PR #1 created"))
    merge = MagicMock(invoke=MagicMock(return_value="Merged PR #1"))
    monkeypatch.setattr(workflow, "create_pull_request", create)
    monkeypatch.setattr(workflow, "merge_pull_request", merge)
    return create, merge


async def _run(config: RunnableConfig, graph_input: Any) -> dict[str, Any]:
    async for _ in workflow.graph.astream(graph_input, config=config):
        pass
    return workflow.graph.get_state(config).values


def _add_project(item: dict[str, str]) -> AgentDecision:
    return AgentDecision(
        next_action="propose_edit",
        edit_plan=EditPlan(operation="add_item", collection_path="projects", item=item, **_BASE),
    )


@pytest.mark.asyncio
async def test_complete_add_goes_straight_to_approval(
    _mock_llm: _Script, commit: MagicMock, thread_config: RunnableConfig
) -> None:
    _mock_llm.decisions = [
        _add_project({"title": "New", "short": "s", "techStack": "t", "whatIBuilt": "w"})
    ]
    values = await _run(thread_config, {"messages": [HumanMessage("add a project")]})

    assert values["next_action"] == "await_approval"
    commit.invoke.assert_called_once()


@pytest.mark.asyncio
async def test_underspecified_add_clarifies_then_proceeds(
    _mock_llm: _Script, commit: MagicMock, thread_config: RunnableConfig
) -> None:
    _mock_llm.decisions = [
        _add_project({"title": "New"}),  # missing short/techStack/whatIBuilt
        _add_project({"title": "New", "short": "s", "techStack": "t", "whatIBuilt": "w"}),
    ]

    paused = await _run(thread_config, {"messages": [HumanMessage("add a project called New")]})
    assert paused["next_action"] == "await_clarify"
    assert "techStack" in paused["clarify_question"]
    assert "whatIBuilt" in paused["clarify_question"]
    commit.invoke.assert_not_called()

    resumed = await _run(thread_config, Command(resume="short s, tech t, built w"))
    assert resumed["next_action"] == "await_approval"
    commit.invoke.assert_called_once()


@pytest.mark.asyncio
async def test_approve_deploys_via_pr(
    _mock_llm: _Script,
    commit: MagicMock,
    pr_tools: tuple[MagicMock, MagicMock],
    thread_config: RunnableConfig,
) -> None:
    create, merge = pr_tools
    _mock_llm.decisions = [
        _add_project({"title": "New", "short": "s", "techStack": "t", "whatIBuilt": "w"})
    ]
    await _run(thread_config, {"messages": [HumanMessage("add a project")]})

    await _run(thread_config, Command(resume="yes"))
    create.invoke.assert_called_once()
    merge.invoke.assert_called_once_with({"branch_name": "edit-branch"})


@pytest.mark.asyncio
async def test_reject_opens_no_pr(
    _mock_llm: _Script,
    commit: MagicMock,
    pr_tools: tuple[MagicMock, MagicMock],
    thread_config: RunnableConfig,
) -> None:
    create, merge = pr_tools
    _mock_llm.decisions = [
        AgentDecision(
            next_action="propose_edit",
            edit_plan=EditPlan(
                operation="remove_item",
                collection_path="projects",
                item_identifier="Fake News Detector",
                **_BASE,
            ),
        )
    ]
    paused = await _run(thread_config, {"messages": [HumanMessage("remove Fake News Detector")]})
    assert paused["next_action"] == "await_approval"

    values = await _run(thread_config, Command(resume="no"))
    assert values["next_action"] == "cancel"
    create.invoke.assert_not_called()
    merge.invoke.assert_not_called()


@pytest.mark.asyncio
async def test_set_asset_without_attachment_asks_for_a_file(
    _mock_llm: _Script, thread_config: RunnableConfig
) -> None:
    _mock_llm.decisions = [
        AgentDecision(
            next_action="propose_edit",
            edit_plan=EditPlan(operation="set_asset", asset_field="hero.resumeUrl", **_BASE),
        )
    ]
    values = await _run(
        thread_config, {"messages": [HumanMessage("update my resume")], "attachment": None}
    )
    assert values["next_action"] == "await_clarify"
    assert "attach" in values["clarify_question"].lower()


@pytest.mark.asyncio
async def test_set_asset_with_attachment_uploads(
    _mock_llm: _Script, monkeypatch: pytest.MonkeyPatch, thread_config: RunnableConfig
) -> None:
    upload = MagicMock(invoke=MagicMock(return_value=_OK_COMMIT))
    monkeypatch.setattr(workflow, "upload_asset_and_point", upload)
    _mock_llm.decisions = [
        AgentDecision(
            next_action="propose_edit",
            edit_plan=EditPlan(operation="set_asset", asset_field="hero.resumeUrl", **_BASE),
        )
    ]
    attachment = {
        "name": "resume.pdf",
        "type": "application/pdf",
        "content": base64.b64encode(b"%PDF-1.4 fake").decode(),
    }
    values = await _run(
        thread_config,
        {"messages": [HumanMessage("use this as my resume")], "attachment": attachment},
    )
    assert values["next_action"] == "await_approval"
    upload.invoke.assert_called_once()
    # The committed asset path is content-hashed under public/.
    call_args = upload.invoke.call_args.args[0]
    assert call_args["asset_repo_path"].startswith("public/resume-")
    assert call_args["asset_repo_path"].endswith(".pdf")


_CODE_FILE = '<h1 className="text-red-500">AMRUTHA</h1>'


def _mock_code_read(monkeypatch: pytest.MonkeyPatch, schema_json: str, content_json: str) -> None:
    """Make read_file_content also return code for the page.tsx path."""

    def read_side(arg: dict[str, str]) -> str:
        path = arg["file_path"]
        if path == SCHEMA_PATH:
            return schema_json
        if path == "src/app/page.tsx":
            return _CODE_FILE
        return content_json

    fake = MagicMock()
    fake.invoke.side_effect = read_side
    monkeypatch.setattr(workflow, "read_file_content", fake)


def _edit_code(old: str, new: str) -> AgentDecision:
    return AgentDecision(
        next_action="propose_edit",
        edit_plan=EditPlan(
            operation="edit_code",
            file_path="src/app/page.tsx",
            old_string=old,
            new_string=new,
            **_BASE,
        ),
    )


@pytest.mark.asyncio
async def test_edit_code_applies_and_awaits_approval(
    _mock_llm: _Script,
    monkeypatch: pytest.MonkeyPatch,
    sample_schema_json: str,
    sample_full_content_json: str,
    thread_config: RunnableConfig,
) -> None:
    _mock_code_read(monkeypatch, sample_schema_json, sample_full_content_json)
    commit_code = MagicMock(invoke=MagicMock(return_value=_OK_COMMIT))
    monkeypatch.setattr(workflow, "commit_code_file", commit_code)
    _mock_llm.decisions = [_edit_code("text-red-500", "text-green-500")]

    values = await _run(thread_config, {"messages": [HumanMessage("make the heading green")]})

    assert values["next_action"] == "await_approval"
    committed = commit_code.invoke.call_args.args[0]
    assert committed["file_path"] == "src/app/page.tsx"
    assert "text-green-500" in committed["new_content"]
    assert "text-red-500" not in committed["new_content"]


@pytest.mark.asyncio
async def test_edit_code_with_unmatched_anchor_is_rejected(
    _mock_llm: _Script,
    monkeypatch: pytest.MonkeyPatch,
    sample_schema_json: str,
    sample_full_content_json: str,
    thread_config: RunnableConfig,
) -> None:
    _mock_code_read(monkeypatch, sample_schema_json, sample_full_content_json)
    commit_code = MagicMock()
    monkeypatch.setattr(workflow, "commit_code_file", commit_code)
    # old_string that doesn't exist in the file -> hard reject, never commits.
    _mock_llm.decisions = [_edit_code("text-blue-900", "text-green-500")]

    values = await _run(thread_config, {"messages": [HumanMessage("make it green")]})

    assert values["next_action"] == "answer"
    assert "isn't valid" in values["messages"][-1].content
    commit_code.invoke.assert_not_called()


@pytest.mark.asyncio
async def test_edit_code_build_failure_is_not_deployed(
    _mock_llm: _Script,
    monkeypatch: pytest.MonkeyPatch,
    sample_schema_json: str,
    sample_full_content_json: str,
    thread_config: RunnableConfig,
) -> None:
    from app.core.vercel import VercelDeployment

    _mock_code_read(monkeypatch, sample_schema_json, sample_full_content_json)
    monkeypatch.setattr(
        workflow, "commit_code_file", MagicMock(invoke=MagicMock(return_value=_OK_COMMIT))
    )
    settings = workflow.get_settings()
    monkeypatch.setattr(settings, "vercel_api_token", "tok")
    monkeypatch.setattr(settings, "vercel_project_id", "prj")

    async def failed_build(*_a: Any, **_k: Any) -> VercelDeployment:
        return VercelDeployment(url="https://broken", state="ERROR", deployment_id="d1")

    monkeypatch.setattr(workflow, "wait_for_build_result", failed_build)
    _mock_llm.decisions = [_edit_code("text-red-500", "text-green-500")]

    values = await _run(thread_config, {"messages": [HumanMessage("make the heading green")]})

    assert values["next_action"] == "answer"
    assert "broke the Vercel build" in values["messages"][-1].content
