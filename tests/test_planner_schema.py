"""Tests that the structured-output schema itself blocks the original bug.

The original bug: a small LLM emitted a bare JSON number (e.g. `9`) where the
code expected a formatted string (`"9.0"`), and nothing validated the type
before it reached a file write. `EditPlan.new_value` is declared `str`, and
Pydantic v2's default (lax) mode does not silently coerce numbers to strings
- it raises. That turns the old silent-corruption failure into a hard,
catchable validation error before any tool is ever invoked.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.models.plans import AgentDecision, EditPlan, RepoQueryPlan

_VALID_EDIT_KWARGS = {
    "target_field": "education.entries[0].cgpa",
    "reasoning": "User asked to update their CGPA.",
    "branch_name": "update-cgpa",
    "commit_message": "Update CGPA",
}


def test_new_value_accepts_a_properly_formatted_string() -> None:
    plan = EditPlan(new_value="9.0", **_VALID_EDIT_KWARGS)
    assert plan.new_value == "9.0"


@pytest.mark.parametrize("bare_number", [9, 9.0])
def test_new_value_rejects_a_bare_json_number_instead_of_silently_truncating_it(
    bare_number: float,
) -> None:
    with pytest.raises(ValidationError):
        EditPlan(new_value=bare_number, **_VALID_EDIT_KWARGS)  # type: ignore[arg-type]


def test_branch_name_pattern_rejects_unsafe_characters() -> None:
    with pytest.raises(ValidationError):
        EditPlan(new_value="9.0", **{**_VALID_EDIT_KWARGS, "branch_name": "update cgpa; rm -rf"})


def test_agent_decision_round_trips_an_edit_plan() -> None:
    edit_plan = EditPlan(new_value="9.0", **_VALID_EDIT_KWARGS)
    decision = AgentDecision(next_action="plan_edit", edit_plan=edit_plan)

    assert decision.next_action == "plan_edit"
    assert decision.edit_plan is not None
    assert decision.edit_plan.new_value == "9.0"


def test_agent_decision_supports_repo_query() -> None:
    decision = AgentDecision(
        next_action="read",
        repo_query=RepoQueryPlan(action="read", target_path="src/content/site-content.json"),
    )
    assert decision.repo_query is not None
    assert decision.repo_query.target_path == "src/content/site-content.json"
