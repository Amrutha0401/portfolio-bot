"""Regression tests for structural JSON-path content editing.

These tests directly target the bug class this rewrite exists to fix: editing
one field must never corrupt another, and a malformed value must be rejected
before it's ever written.
"""

from __future__ import annotations

import json

import pytest

from app.agents.content_editor import apply_edit, load_manifest, validate_value


def test_editing_cgpa_only_changes_that_field(
    sample_manifest_json: str, sample_content_json: str
) -> None:
    manifest = load_manifest(sample_manifest_json)

    updated = apply_edit(sample_content_json, manifest, "education.entries[0].cgpa", "9.0")
    updated_data = json.loads(updated)

    assert updated_data["education"]["entries"][0]["cgpa"] == "9.0"
    # Every other field must be byte-identical to the original.
    original_data = json.loads(sample_content_json)
    original_data["education"]["entries"][0]["cgpa"] = "9.0"
    assert updated_data == original_data


def test_editing_hero_tagline_leaves_every_other_key_untouched(
    sample_manifest_json: str, sample_content_json: str
) -> None:
    manifest = load_manifest(sample_manifest_json)

    updated_data = json.loads(
        apply_edit(sample_content_json, manifest, "hero.tagline", "New tagline")
    )
    original_data = json.loads(sample_content_json)

    assert updated_data["hero"]["tagline"] == "New tagline"
    assert updated_data["education"] == original_data["education"]
    assert updated_data["about"] == original_data["about"]


def test_out_of_manifest_field_is_rejected(
    sample_manifest_json: str, sample_content_json: str
) -> None:
    manifest = load_manifest(sample_manifest_json)

    with pytest.raises(ValueError, match="not an editable field"):
        apply_edit(sample_content_json, manifest, "hero.photoUrl", "/new.jpg")


@pytest.mark.parametrize("malformed_value", ["nine", "9.0.1", "", "9,0"])
def test_malformed_decimal_value_is_rejected_before_any_write(
    sample_manifest_json: str, sample_content_json: str, malformed_value: str
) -> None:
    manifest = load_manifest(sample_manifest_json)

    with pytest.raises(ValueError, match="does not match format"):
        apply_edit(sample_content_json, manifest, "education.entries[0].cgpa", malformed_value)


def test_valid_decimal_value_passes_validation(sample_manifest_json: str) -> None:
    manifest = load_manifest(sample_manifest_json)
    validate_value(manifest["education.entries[0].cgpa"], "9.0")  # must not raise
    validate_value(manifest["education.entries[0].cgpa"], "10")  # must not raise
