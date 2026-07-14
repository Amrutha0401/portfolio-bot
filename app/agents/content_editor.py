"""Structural (JSON path-based) editing of the portfolio's site-content.json.

No text scanning: the file is parsed as JSON, the target field is located via
plain dict/list indexing against a path declared in content-manifest.json, the
new value is format-validated, and the whole structure is re-serialized. This
is what prevents the bug class where an LLM-authored replacement string (or a
bare JSON number where a formatted string was expected) could silently
corrupt an unrelated span of a hand-patched source file.
"""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel

_PATH_SEGMENT_RE = re.compile(r"([^.\[\]]+)|\[(\d+)\]")

_FORMAT_VALIDATORS: dict[str, re.Pattern[str]] = {
    "decimal-string": re.compile(r"^\d+(\.\d+)?$"),
    "url": re.compile(r"^https?://\S+$"),
    "path-or-url": re.compile(r"^(/\S+|https?://\S+)$"),
}


class ManifestField(BaseModel):
    """One legal editable field, as declared in content-manifest.json."""

    path: str
    type: str
    format: str | None = None
    description: str = ""


def load_manifest(manifest_json: str) -> dict[str, ManifestField]:
    """Parse content-manifest.json into a lookup keyed by field path.

    Args:
        manifest_json: Raw JSON text of content-manifest.json.

    Returns:
        Mapping of field path to its ManifestField declaration.
    """
    raw = json.loads(manifest_json)
    return {field["path"]: ManifestField.model_validate(field) for field in raw["fields"]}


def _parse_path(path: str) -> list[str | int]:
    """Split a manifest path (e.g. 'education.entries[0].cgpa') into its dict/list segments."""
    segments: list[str | int] = []
    for name, index in _PATH_SEGMENT_RE.findall(path):
        segments.append(int(index) if index else name)
    return segments


def validate_value(field: ManifestField, new_value: str) -> None:
    """Validate `new_value` against the manifest's declared format for `field`.

    Args:
        field: The manifest field being edited.
        new_value: The proposed new value.

    Raises:
        ValueError: If the value doesn't match the field's required format.
    """
    pattern = _FORMAT_VALIDATORS.get(field.format or "")
    if pattern is not None and not pattern.match(new_value):
        raise ValueError(
            f"Value '{new_value}' does not match format '{field.format}' for field '{field.path}'"
        )


def apply_edit(
    content_json: str,
    manifest: dict[str, ManifestField],
    target_field: str,
    new_value: str,
) -> str:
    """Set `target_field` to `new_value` inside `content_json`, returning the updated document.

    No text scanning: the JSON is parsed, walked to the target field by real
    dict/list indexing, and re-serialized whole.

    Args:
        content_json: Raw JSON text of site-content.json.
        manifest: Legal fields, as returned by `load_manifest`.
        target_field: Manifest-declared field path to edit, e.g. 'education.entries[0].cgpa'.
        new_value: The new value to set, always a string.

    Returns:
        The full JSON document, re-serialized with only `target_field` changed.

    Raises:
        ValueError: If `target_field` isn't in the manifest, `new_value` fails format
            validation, or the path doesn't resolve inside the parsed content.
    """
    field = manifest.get(target_field)
    if field is None:
        raise ValueError(
            f"'{target_field}' is not an editable field (not in content-manifest.json)"
        )

    validate_value(field, new_value)

    data: Any = json.loads(content_json)
    segments = _parse_path(target_field)

    node = data
    for segment in segments[:-1]:
        node = node[segment]
    node[segments[-1]] = new_value

    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"
