"""Tests that the structured-output schema itself blocks the value-corruption bug class.

The original bug: a small LLM emitted a bare JSON number (e.g. `9`) where the
code expected a formatted string (`"9.0"`), and nothing validated the type
before it reached a file write. `EditPlan.value` and every `EditPlan.item`
value are declared `str`, and Pydantic v2 does not silently coerce numbers to
strings - it raises. That turns silent corruption into a catchable validation
error before any tool is invoked.
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from app.models.plans import AgentDecision, EditPlan, RepoQueryPlan

_BASE: dict[str, Any] = {
    "reasoning": "User asked for a change.",
    "branch_name": "update-cgpa",
    "commit_message": "Update CGPA",
}


def test_set_plan_accepts_a_string_value() -> None:
    plan = EditPlan(operation="set", target_field="education.entries[0].cgpa", value="9.0", **_BASE)
    assert plan.value == "9.0"


@pytest.mark.parametrize("bare_number", [9, 9.0])
def test_set_value_rejects_a_bare_json_number(bare_number: float) -> None:
    with pytest.raises(ValidationError):
        EditPlan(
            operation="set",
            target_field="education.entries[0].cgpa",
            value=bare_number,  # type: ignore[arg-type]
            **_BASE,
        )


def test_item_values_reject_a_bare_json_number() -> None:
    # A hallucinated numeric rating must arrive as a string; the editor coerces it later.
    with pytest.raises(ValidationError):
        EditPlan(
            operation="add_item",
            collection_path="skillCategories[Programming].skills",
            item={"name": "Rust", "rating": 4},  # type: ignore[dict-item]
            **_BASE,
        )


def test_operation_is_required() -> None:
    with pytest.raises(ValidationError):
        EditPlan(target_field="hero.tagline", value="x", **_BASE)


def test_branch_name_pattern_rejects_unsafe_characters() -> None:
    with pytest.raises(ValidationError):
        EditPlan(
            operation="set",
            target_field="hero.tagline",
            value="x",
            **{**_BASE, "branch_name": "add project; rm -rf"},
        )


def test_agent_decision_round_trips_an_add_item_plan() -> None:
    plan = EditPlan(
        operation="add_item",
        collection_path="projects",
        item={"title": "New", "short": "s", "techStack": "t", "whatIBuilt": "w"},
        **_BASE,
    )
    decision = AgentDecision(next_action="propose_edit", edit_plan=plan)
    assert decision.next_action == "propose_edit"
    assert decision.edit_plan is not None
    assert decision.edit_plan.operation == "add_item"
    assert decision.edit_plan.item == {
        "title": "New",
        "short": "s",
        "techStack": "t",
        "whatIBuilt": "w",
    }


def test_agent_decision_supports_repo_query() -> None:
    decision = AgentDecision(
        next_action="read",
        repo_query=RepoQueryPlan(action="read", target_path="src/content/site-content.json"),
    )
    assert decision.repo_query is not None
    assert decision.repo_query.target_path == "src/content/site-content.json"
