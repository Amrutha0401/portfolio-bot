"""Structured LLM output schemas the planner is constrained to produce.

Binding the LLM call to `AgentDecision` via `with_structured_output` keeps the
planner inside a closed action space and forces every value through Pydantic
before it can reach a file write. `EditPlan.item` values and `EditPlan.value`
stay `str` (the type-safety guard that fixed the original CGPA bug); numeric
coercion (e.g. a skill rating) happens later, in `content_editor.build_item`,
against the collection template.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

EditOperation = Literal["set", "add_item", "edit_item", "remove_item", "append_string", "set_asset"]


class RepoQueryPlan(BaseModel):
    """A request to list a directory or read a file from the portfolio repo."""

    action: Literal["list", "read"] = Field(
        ..., description="Whether to list a directory or read a file"
    )
    target_path: str = Field(..., description="Repo-relative directory or file path")


class EditPlan(BaseModel):
    """A validated, operation-carrying edit request against site-content.json.

    Only the fields relevant to `operation` need be set:
    - set            -> target_field, value
    - add_item       -> collection_path, item
    - edit_item      -> collection_path, item_identifier, item
    - remove_item    -> collection_path, item_identifier
    - append_string  -> array_path, value
    - set_asset      -> asset_field   (the file itself comes from the attachment)
    """

    operation: EditOperation = Field(..., description="Which edit operation to perform")
    target_field: str | None = Field(
        default=None, description="Scalar field path, for operation 'set'"
    )
    collection_path: str | None = Field(
        default=None,
        description="Collection path for item ops, e.g. 'projects' or 'skillCategories[Programming].skills'",  # noqa: E501
    )
    array_path: str | None = Field(
        default=None, description="String-array path, for operation 'append_string'"
    )
    item_identifier: str | None = Field(
        default=None,
        description="Identifier of the existing item to edit/remove (its identifyBy value)",
    )
    item: dict[str, str] | None = Field(
        default=None,
        description="Field->value map for add_item/edit_item. ONLY values the user actually gave; "
        "omit anything they didn't provide (the system will ask). Never invent values.",
    )
    value: str | None = Field(
        default=None, description="New value for 'set' or the string for 'append_string'"
    )
    asset_field: str | None = Field(
        default=None,
        description="Content field to point at an uploaded file, e.g. 'hero.resumeUrl' (set_asset)",
    )
    reasoning: str = Field(
        ..., description="One-sentence justification, shown to the human for approval"
    )
    branch_name: str = Field(
        ..., pattern=r"^[\w\-/]+$", description="Git branch name to commit the change to"
    )
    commit_message: str = Field(..., description="Commit message describing the change")


class AgentDecision(BaseModel):
    """Top-level planner output: browse the repo, propose an edit, or answer directly."""

    next_action: Literal["list", "read", "propose_edit", "answer"] = Field(
        ..., description="Which action the agent should take next"
    )
    repo_query: RepoQueryPlan | None = Field(
        default=None, description="Set when next_action is 'list' or 'read'"
    )
    edit_plan: EditPlan | None = Field(
        default=None, description="Set when next_action is 'propose_edit'"
    )
    direct_answer: str | None = Field(default=None, description="Set when next_action is 'answer'")
