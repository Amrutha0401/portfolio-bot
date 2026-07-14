"""Full graph runs with the LLM, GitHub, and Vercel calls mocked.

Covers both resume paths of the native `interrupt()` / `Command(resume=...)`
human-in-the-loop flow: approve (-> deployer) and reject (-> cancelled, no PR).
"""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

from app.agents import workflow
from app.models.plans import AgentDecision, EditPlan

_EDIT_PLAN = EditPlan(
    target_field="education.entries[0].cgpa",
    new_value="9.0",
    reasoning="User asked to update their CGPA.",
    branch_name="update-cgpa",
    commit_message="Update CGPA",
)
_EDIT_DECISION = AgentDecision(next_action="plan_edit", edit_plan=_EDIT_PLAN)


@pytest.fixture
def thread_config() -> RunnableConfig:
    return RunnableConfig(configurable={"thread_id": "test-thread"})


@pytest.fixture(autouse=True)
def _mock_planner_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    """Force the planner to always emit a fixed edit plan, without calling NVIDIA."""
    fake_structured_llm = MagicMock()
    fake_structured_llm.invoke.return_value = _EDIT_DECISION
    fake_llm = MagicMock()
    fake_llm.with_structured_output.return_value = fake_structured_llm
    monkeypatch.setattr(workflow, "_get_llm", lambda: fake_llm)


@pytest.fixture(autouse=True)
def _mock_manifest_read(monkeypatch: pytest.MonkeyPatch, sample_manifest_json: str) -> None:
    """Skip the real GitHub read for content-manifest.json."""
    fake_tool = MagicMock()
    fake_tool.invoke.return_value = sample_manifest_json
    monkeypatch.setattr(workflow, "read_file_content", fake_tool)


@pytest.fixture(autouse=True)
def _mock_no_vercel_token(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure field_edit_node skips the real Vercel API call."""
    settings = workflow.get_settings()
    monkeypatch.setattr(settings, "vercel_api_token", "")
    monkeypatch.setattr(settings, "vercel_project_id", "")


async def _run_to_first_pause(config: RunnableConfig) -> dict[str, Any]:
    async for _ in workflow.graph.astream(
        {"messages": [HumanMessage(content="update my cgpa to 9.0")]}, config=config
    ):
        pass
    return workflow.graph.get_state(config).values


@pytest.mark.asyncio
async def test_edit_plan_pauses_for_approval(
    monkeypatch: pytest.MonkeyPatch, thread_config: RunnableConfig
) -> None:
    fake_apply_edit = MagicMock()
    fake_apply_edit.invoke.return_value = json.dumps(
        {
            "status": "ok",
            "message": "Updated 'education.entries[0].cgpa' on branch 'update-cgpa'",
            "commit_sha": "abc1234",
        }
    )
    monkeypatch.setattr(workflow, "apply_content_edit", fake_apply_edit)

    values = await _run_to_first_pause(thread_config)

    assert values["next_action"] == "await_approval"
    assert "pending build" in values["preview_url"]
    fake_apply_edit.invoke.assert_called_once_with(
        {
            "target_field": "education.entries[0].cgpa",
            "new_value": "9.0",
            "branch_name": "update-cgpa",
            "commit_message": "Update CGPA",
        }
    )


@pytest.mark.asyncio
async def test_approval_deploys_via_pr_create_and_merge(
    monkeypatch: pytest.MonkeyPatch, thread_config: RunnableConfig
) -> None:
    monkeypatch.setattr(
        workflow,
        "apply_content_edit",
        MagicMock(
            invoke=MagicMock(
                return_value=json.dumps(
                    {
                        "status": "ok",
                        "message": "Updated field on branch 'update-cgpa'",
                        "commit_sha": "abc1234",
                    }
                )
            )
        ),
    )
    fake_create_pr = MagicMock(invoke=MagicMock(return_value="PR #1 created"))
    fake_merge_pr = MagicMock(invoke=MagicMock(return_value="Merged PR #1"))
    monkeypatch.setattr(workflow, "create_pull_request", fake_create_pr)
    monkeypatch.setattr(workflow, "merge_pull_request", fake_merge_pr)

    await _run_to_first_pause(thread_config)

    final_events = [
        event async for event in workflow.graph.astream(Command(resume="yes"), config=thread_config)
    ]

    fake_create_pr.invoke.assert_called_once()
    fake_merge_pr.invoke.assert_called_once_with({"branch_name": "update-cgpa"})
    assert any("deployer" in event for event in final_events)


@pytest.mark.asyncio
async def test_rejection_cancels_without_deploying(
    monkeypatch: pytest.MonkeyPatch, thread_config: RunnableConfig
) -> None:
    monkeypatch.setattr(
        workflow,
        "apply_content_edit",
        MagicMock(
            invoke=MagicMock(
                return_value=json.dumps(
                    {
                        "status": "ok",
                        "message": "Updated field on branch 'update-cgpa'",
                        "commit_sha": "abc1234",
                    }
                )
            )
        ),
    )
    fake_create_pr = MagicMock()
    fake_merge_pr = MagicMock()
    monkeypatch.setattr(workflow, "create_pull_request", fake_create_pr)
    monkeypatch.setattr(workflow, "merge_pull_request", fake_merge_pr)

    await _run_to_first_pause(thread_config)

    async for _ in workflow.graph.astream(Command(resume="no"), config=thread_config):
        pass

    values = workflow.graph.get_state(thread_config).values
    assert values["next_action"] == "cancel"
    fake_create_pr.invoke.assert_not_called()
    fake_merge_pr.invoke.assert_not_called()
