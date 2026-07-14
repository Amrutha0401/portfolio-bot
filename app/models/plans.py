"""Structured LLM output schemas the planner is constrained to produce.

Binding the LLM call to `AgentDecision` via `with_structured_output` means
`EditPlan.new_value` is validated as `str` by Pydantic before it can ever
reach a file write — this is what prevents an LLM from silently emitting a
bare JSON number (e.g. `9` instead of `"9.0"`) and corrupting a value.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class RepoQueryPlan(BaseModel):
    """A request to list a directory or read a file from the portfolio repo."""

    action: Literal["list", "read"] = Field(
        ..., description="Whether to list a directory or read a file"
    )
    target_path: str = Field(..., description="Repo-relative directory or file path")


class EditPlan(BaseModel):
    """A validated request to change exactly one manifest field in site-content.json."""

    target_field: str = Field(
        ...,
        description="Manifest field path, e.g. 'education.entries[0].cgpa'",
    )
    new_value: str = Field(
        ...,
        description="The new value, always as a string regardless of the field's semantic type",
    )
    reasoning: str = Field(
        ..., description="One-sentence justification, shown to the human for approval"
    )
    branch_name: str = Field(
        ..., pattern=r"^[\w\-/]+$", description="Git branch name to commit the change to"
    )
    commit_message: str = Field(..., description="Commit message describing the change")


class AgentDecision(BaseModel):
    """Top-level planner output: exactly one of a repo query, an edit plan, or a direct answer."""

    next_action: Literal["list", "read", "plan_edit", "answer"] = Field(
        ..., description="Which action the agent should take next"
    )
    repo_query: RepoQueryPlan | None = Field(
        default=None, description="Set when next_action is 'list' or 'read'"
    )
    edit_plan: EditPlan | None = Field(
        default=None, description="Set when next_action is 'plan_edit'"
    )
    direct_answer: str | None = Field(default=None, description="Set when next_action is 'answer'")
