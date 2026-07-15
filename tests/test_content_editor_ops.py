"""Unit tests for the Phase-2 schema-driven edit operations.

These lock in the guardrails that make dynamic add/edit/remove safe: required
fields enforced, unknown fields rejected, types coerced, nested collections
resolved by identifier, and nothing outside the targeted item ever changes.
"""

from __future__ import annotations

import json

import pytest

from app.agents.content_editor import (
    add_item,
    append_string,
    build_item,
    edit_item,
    load_schema,
    missing_required,
    remove_item,
    set_scalar,
)


def test_missing_required_returns_exactly_the_empty_slots(sample_schema_json: str) -> None:
    schema = load_schema(sample_schema_json)
    projects = schema.collection("projects")
    assert projects is not None
    missing = missing_required(projects, {"title": "X", "short": "Y"})
    assert set(missing) == {"techStack", "whatIBuilt"}


def test_missing_required_ignores_auto_and_optional(sample_schema_json: str) -> None:
    schema = load_schema(sample_schema_json)
    experiences = schema.collection("experiences")
    assert experiences is not None
    # 'id' is auto (never required of the user); only company+role are required.
    assert missing_required(experiences, {"company": "Acme", "role": "Intern"}) == []


def test_add_project_appends_and_leaves_others_untouched(
    sample_schema_json: str, sample_full_content_json: str
) -> None:
    schema = load_schema(sample_schema_json)
    updated = add_item(
        sample_full_content_json,
        schema,
        "projects",
        {
            "title": "New Project",
            "short": "A summary.",
            "techStack": "Rust",
            "whatIBuilt": "Built a thing.",
        },
    )
    data = json.loads(updated)
    assert [p["title"] for p in data["projects"]] == ["Fake News Detector", "New Project"]
    # Optional field with a default is filled; the pre-existing project is unchanged.
    assert data["projects"][1]["liveUrl"] == ""
    assert data["projects"][0] == json.loads(sample_full_content_json)["projects"][0]


def test_add_item_rejects_missing_required(
    sample_schema_json: str, sample_full_content_json: str
) -> None:
    schema = load_schema(sample_schema_json)
    with pytest.raises(ValueError, match="Missing required field"):
        add_item(sample_full_content_json, schema, "projects", {"title": "Only a title"})


def test_add_item_rejects_unknown_field(
    sample_schema_json: str, sample_full_content_json: str
) -> None:
    schema = load_schema(sample_schema_json)
    with pytest.raises(ValueError, match="Unknown field"):
        add_item(
            sample_full_content_json,
            schema,
            "projects",
            {
                "title": "X",
                "short": "Y",
                "techStack": "Z",
                "whatIBuilt": "W",
                "hallucinated": "nope",
            },
        )


def test_add_item_rejects_duplicate_identifier(
    sample_schema_json: str, sample_full_content_json: str
) -> None:
    schema = load_schema(sample_schema_json)
    with pytest.raises(ValueError, match="already exists"):
        add_item(
            sample_full_content_json,
            schema,
            "projects",
            {
                "title": "Fake News Detector",
                "short": "Y",
                "techStack": "Z",
                "whatIBuilt": "W",
            },
        )


def test_experience_id_is_auto_slugged_from_company(
    sample_schema_json: str, sample_full_content_json: str
) -> None:
    schema = load_schema(sample_schema_json)
    updated = add_item(
        sample_full_content_json,
        schema,
        "experiences",
        {"company": "Samsung PRISM · R&D", "role": "Intern"},
    )
    new = json.loads(updated)["experiences"][-1]
    assert new["id"] == "samsung-prism-r-d"


def test_build_item_coerces_integer_and_enforces_range(sample_schema_json: str) -> None:
    schema = load_schema(sample_schema_json)
    skills = schema.collection("skillCategories[].skills")
    assert skills is not None
    item = build_item(skills, {"name": "Rust", "rating": "4", "note": "Systems work."})
    assert item["rating"] == 4  # coerced str -> int
    with pytest.raises(ValueError, match="must be <= 5"):
        build_item(skills, {"name": "Rust", "rating": "9", "note": "x"})


def test_add_nested_skill_resolves_parent_by_identifier(
    sample_schema_json: str, sample_full_content_json: str
) -> None:
    schema = load_schema(sample_schema_json)
    updated = add_item(
        sample_full_content_json,
        schema,
        "skillCategories[Programming].skills",
        {"name": "Rust", "rating": "4", "note": "Systems work."},
    )
    skills = json.loads(updated)["skillCategories"][0]["skills"]
    assert [s["name"] for s in skills] == ["Python", "Rust"]
    assert skills[1]["rating"] == 4


def test_edit_item_merges_only_provided_fields(
    sample_schema_json: str, sample_full_content_json: str
) -> None:
    schema = load_schema(sample_schema_json)
    updated = edit_item(
        sample_full_content_json,
        schema,
        "projects",
        "Fake News Detector",
        {"short": "Updated summary."},
    )
    project = json.loads(updated)["projects"][0]
    assert project["short"] == "Updated summary."
    assert project["techStack"] == "DistilBERT"  # untouched


def test_edit_item_unknown_identifier_raises(
    sample_schema_json: str, sample_full_content_json: str
) -> None:
    schema = load_schema(sample_schema_json)
    with pytest.raises(ValueError, match="No project found"):
        edit_item(sample_full_content_json, schema, "projects", "Nonexistent", {"short": "x"})


def test_remove_item_deletes_only_the_target(
    sample_schema_json: str, sample_full_content_json: str
) -> None:
    schema = load_schema(sample_schema_json)
    updated = remove_item(sample_full_content_json, schema, "projects", "Fake News Detector")
    assert json.loads(updated)["projects"] == []


def test_remove_item_unknown_identifier_raises(
    sample_schema_json: str, sample_full_content_json: str
) -> None:
    schema = load_schema(sample_schema_json)
    with pytest.raises(ValueError, match="No project found"):
        remove_item(sample_full_content_json, schema, "projects", "Nonexistent")


def test_append_string_pushes_onto_array(
    sample_schema_json: str, sample_full_content_json: str
) -> None:
    schema = load_schema(sample_schema_json)
    updated = append_string(sample_full_content_json, schema, "about.focusAreas", "Robotics")
    assert json.loads(updated)["about"]["focusAreas"] == [
        "Computer Vision",
        "Deep Learning",
        "Robotics",
    ]


def test_append_string_rejects_unregistered_array(
    sample_schema_json: str, sample_full_content_json: str
) -> None:
    schema = load_schema(sample_schema_json)
    with pytest.raises(ValueError, match="not a registered string array"):
        append_string(sample_full_content_json, schema, "about.snapshot", "x")


def test_set_scalar_validates_format(
    sample_schema_json: str, sample_full_content_json: str
) -> None:
    schema = load_schema(sample_schema_json)
    updated = set_scalar(sample_full_content_json, schema, "education.entries[0].cgpa", "9.1")
    assert json.loads(updated)["education"]["entries"][0]["cgpa"] == "9.1"
    with pytest.raises(ValueError, match="does not match format"):
        set_scalar(sample_full_content_json, schema, "education.entries[0].cgpa", "nine")


def test_url_or_empty_format_allows_blank_and_url(
    sample_schema_json: str, sample_full_content_json: str
) -> None:
    schema = load_schema(sample_schema_json)
    # blank liveUrl is fine (default)
    ok = add_item(
        sample_full_content_json,
        schema,
        "projects",
        {
            "title": "Live One",
            "short": "s",
            "techStack": "t",
            "whatIBuilt": "w",
            "liveUrl": "https://example.com",
        },
    )
    assert json.loads(ok)["projects"][-1]["liveUrl"] == "https://example.com"
    with pytest.raises(ValueError, match="does not match format"):
        add_item(
            sample_full_content_json,
            schema,
            "projects",
            {
                "title": "Bad One",
                "short": "s",
                "techStack": "t",
                "whatIBuilt": "w",
                "liveUrl": "not-a-url",
            },
        )
