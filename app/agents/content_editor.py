"""Structural (JSON path-based) editing of the portfolio's site-content.json.

No text scanning: the file is parsed as JSON, the target is located via plain
dict/list indexing against a path declared in content-schema.json, values are
validated/coerced against templates, and the whole structure is re-serialized.
This is what prevents the bug class where an LLM-authored replacement (or a bare
JSON number where a formatted string was expected) could silently corrupt a
hand-patched source file.

The public API (`load_schema` + `set_scalar` / `add_item` / `edit_item` /
`remove_item` / `append_string` / `set_json_path` + `missing_required` /
`build_item`) drives dynamic add/edit/remove of content with template-enforced
guardrails.
"""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

_PATH_SEGMENT_RE = re.compile(r"([^.\[\]]+)|\[(\d+)\]")

# New resolver: a bracket may hold a numeric index or an identifier value.
_SEGMENT_RE = re.compile(r"([^.\[\]]+)|\[([^\]]+)\]")

_FORMAT_VALIDATORS: dict[str, re.Pattern[str]] = {
    "decimal-string": re.compile(r"^\d+(\.\d+)?$"),
    "url": re.compile(r"^https?://\S+$"),
    "path-or-url": re.compile(r"^(/\S+|https?://\S+)$"),
    "url-or-empty": re.compile(r"^$|^https?://\S+$"),
    "year": re.compile(r"^\d{4}$"),
}


class ScalarField(BaseModel):
    """One registered scalar field (path + optional format)."""

    path: str
    type: str
    format: str | None = None
    description: str = ""


def _parse_path(path: str) -> list[str | int]:
    """Split a scalar path (e.g. 'education.entries[0].cgpa') into its dict/list segments."""
    segments: list[str | int] = []
    for name, index in _PATH_SEGMENT_RE.findall(path):
        segments.append(int(index) if index else name)
    return segments


def validate_value(field: ScalarField, new_value: str) -> None:
    """Validate `new_value` against the scalar field's declared format."""
    pattern = _FORMAT_VALIDATORS.get(field.format or "")
    if pattern is not None and not pattern.match(new_value):
        raise ValueError(
            f"Value '{new_value}' does not match format '{field.format}' for field '{field.path}'"
        )


class SchemaField(BaseModel):
    """One field in a collection item template."""

    model_config = ConfigDict(populate_by_name=True)

    name: str
    type: str = "string"
    required: bool = False
    format: str | None = None
    default: Any | None = None
    auto: str | None = None  # e.g. "slug" -> generate from another field
    from_: str | None = Field(default=None, alias="from")  # source field for `auto`
    min: int | None = None
    max: int | None = None
    description: str = ""


class Collection(BaseModel):
    """An editable array of objects (projects, skills, ...)."""

    path: str
    itemName: str  # noqa: N815 - matches the JSON key
    identifyBy: str  # noqa: N815 - matches the JSON key
    fields: list[SchemaField]
    itemDefaults: dict[str, Any] = {}  # noqa: N815 - matches the JSON key
    description: str = ""


class StringArrayTarget(BaseModel):
    """An editable array of plain strings (focus areas, bullets)."""

    path: str
    itemName: str  # noqa: N815 - matches the JSON key
    description: str = ""


class AssetTarget(BaseModel):
    """An uploadable binary asset bound to a content field."""

    field: str
    kind: str
    storeDir: str  # noqa: N815 - matches the JSON key
    extensions: list[str]
    description: str = ""


class CodeFile(BaseModel):
    """An allowlisted source file the agent may edit in the code lane."""

    path: str
    description: str = ""


class ContentSchema(BaseModel):
    """The full editable-surface registry (content-schema.json)."""

    file: str
    scalarFields: list[ScalarField] = []  # noqa: N815 - matches the JSON key
    collections: list[Collection] = []
    stringArrays: list[StringArrayTarget] = []  # noqa: N815 - matches the JSON key
    assets: list[AssetTarget] = []
    codeFiles: list[CodeFile] = []  # noqa: N815 - matches the JSON key

    def scalar(self, path: str) -> ScalarField | None:
        """Look up a scalar field by its path."""
        return next((f for f in self.scalarFields if f.path == path), None)

    def collection(self, path: str) -> Collection | None:
        """Look up a collection by its template path (e.g. 'skillCategories[].skills')."""
        return next((c for c in self.collections if c.path == path), None)

    def string_array(self, path: str) -> StringArrayTarget | None:
        """Look up a string-array target by its template path."""
        return next((s for s in self.stringArrays if s.path == path), None)

    def asset(self, field: str) -> AssetTarget | None:
        """Look up an asset target by the content field it's bound to."""
        return next((a for a in self.assets if a.field == field), None)

    def code_file(self, path: str) -> CodeFile | None:
        """Look up an allowlisted editable code file by its repo path."""
        return next((c for c in self.codeFiles if c.path == path), None)


def load_schema(schema_json: str) -> ContentSchema:
    """Parse content-schema.json into a validated `ContentSchema`."""
    return ContentSchema.model_validate_json(schema_json)


def _slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


def _join_template(parts: list[str]) -> str:
    """Rebuild a collection-template string from walked parts like ['skillCategories', '[]']."""
    out = ""
    for part in parts:
        if part == "[]":
            out += "[]"
        elif out:
            out += f".{part}"
        else:
            out = part
    return out


def template_of(path: str) -> str:
    """Collapse a concrete path's selectors to '[]' so it can match a schema collection path.

    Args:
        path: A concrete path such as 'skillCategories[Programming].skills'.

    Returns:
        The template form, e.g. 'skillCategories[].skills'.
    """
    return re.sub(r"\[[^\]]+\]", "[]", path)


def _resolve_list(data: Any, path: str, schema: ContentSchema) -> list[Any]:  # noqa: ANN401 - parsed JSON
    """Walk `path` and return the target list, resolving `[identifier]` via each level's identifyBy.

    Raises:
        ValueError: If the path doesn't resolve to a list, or an identifier lookup finds no item.
    """
    node = data
    walked: list[str] = []
    for name, bracket in _SEGMENT_RE.findall(path):
        if name:
            node = node[name]
            walked.append(name)
            continue
        if bracket.isdigit():
            node = node[int(bracket)]
            walked.append("[]")
            continue
        # identifier lookup: find the collection template for the list we're indexing into
        template = _join_template(walked)
        collection = schema.collection(template)
        if collection is None:
            raise ValueError(f"No collection registered at '{template}' to resolve '[{bracket}]'")
        match = next(
            (item for item in node if str(item.get(collection.identifyBy)) == bracket), None
        )
        if match is None:
            raise ValueError(
                f"No {collection.itemName} found where {collection.identifyBy}='{bracket}'"
            )
        node = match
        walked.append("[]")
    if not isinstance(node, list):
        raise ValueError(f"Path '{path}' does not point to a list")
    return node


def _coerce_field(field: SchemaField, raw_value: Any) -> Any:  # noqa: ANN401 - JSON value in/out
    """Validate/coerce a single provided value against its field template."""
    if field.type == "integer":
        try:
            number = int(str(raw_value).strip())
        except ValueError as exc:
            raise ValueError(f"Field '{field.name}' must be an integer, got '{raw_value}'") from exc
        if field.min is not None and number < field.min:
            raise ValueError(f"Field '{field.name}' must be >= {field.min}")
        if field.max is not None and number > field.max:
            raise ValueError(f"Field '{field.name}' must be <= {field.max}")
        return number
    text = str(raw_value)
    pattern = _FORMAT_VALIDATORS.get(field.format or "")
    if pattern is not None and not pattern.match(text):
        raise ValueError(
            f"Field '{field.name}' value '{text}' does not match format '{field.format}'"
        )
    return text


def _is_blank(value: Any) -> bool:  # noqa: ANN401 - accepts any JSON value
    return value is None or (isinstance(value, str) and value.strip() == "")


def missing_required(collection: Collection, partial_item: dict[str, Any]) -> list[str]:
    """Return the names of required fields not yet supplied (deterministic completeness check).

    Auto-generated fields (e.g. an id derived from another field) never count as missing.
    """
    return [
        f.name
        for f in collection.fields
        if f.required and f.auto is None and _is_blank(partial_item.get(f.name))
    ]


def build_item(collection: Collection, partial_item: dict[str, Any]) -> dict[str, Any]:
    """Turn a (complete) partial item into a validated, template-shaped object.

    Applies defaults, auto-generates fields, coerces types/formats, and rejects
    any key not declared in the template (blocks hallucinated fields).

    Raises:
        ValueError: On an unknown field, a still-missing required field, or a
            value that fails its type/format validation.
    """
    known = {f.name for f in collection.fields}
    unknown = set(partial_item) - known
    if unknown:
        raise ValueError(
            f"Unknown field(s) for {collection.itemName}: {', '.join(sorted(unknown))}"
        )

    still_missing = missing_required(collection, partial_item)
    if still_missing:
        raise ValueError(f"Missing required field(s): {', '.join(still_missing)}")

    item: dict[str, Any] = dict(collection.itemDefaults)
    for field in collection.fields:
        provided = partial_item.get(field.name)
        if not _is_blank(provided):
            item[field.name] = _coerce_field(field, provided)
        elif field.auto == "slug" and field.from_:
            item[field.name] = _slugify(str(partial_item[field.from_]))
        elif field.default is not None:
            item[field.name] = field.default
        elif field.required:
            raise ValueError(f"Missing required field '{field.name}'")
    return item


def _dump(data: Any) -> str:  # noqa: ANN401 - serializes parsed JSON
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def set_scalar(content_json: str, schema: ContentSchema, target_field: str, value: str) -> str:
    """Overwrite a registered scalar field."""
    field = schema.scalar(target_field)
    if field is None:
        raise ValueError(f"'{target_field}' is not a registered scalar field")
    validate_value(field, value)
    data = json.loads(content_json)
    segments = _parse_path(target_field)
    node = data
    for segment in segments[:-1]:
        node = node[segment]
    node[segments[-1]] = value
    return _dump(data)


def set_json_path(content_json: str, path: str, value: str) -> str:
    """Set a raw dotted/indexed path to `value` without registry validation.

    Used only for asset pointers (e.g. hero.photoUrl), where the field is already
    validated as a registered asset by the caller.
    """
    data = json.loads(content_json)
    segments = _parse_path(path)
    node = data
    for segment in segments[:-1]:
        node = node[segment]
    node[segments[-1]] = value
    return _dump(data)


def add_item(
    content_json: str, schema: ContentSchema, collection_path: str, partial_item: dict[str, Any]
) -> str:
    """Validate and append a new item to a collection."""
    collection = schema.collection(template_of(collection_path))
    if collection is None:
        raise ValueError(f"'{collection_path}' is not a registered collection")
    item = build_item(collection, partial_item)
    data = json.loads(content_json)
    target = _resolve_list(data, collection_path, schema)
    new_id = str(item.get(collection.identifyBy))
    if any(str(existing.get(collection.identifyBy)) == new_id for existing in target):
        raise ValueError(
            f"A {collection.itemName} with {collection.identifyBy}='{new_id}' already exists"
        )
    target.append(item)
    return _dump(data)


def edit_item(
    content_json: str,
    schema: ContentSchema,
    collection_path: str,
    identifier: str,
    partial_item: dict[str, Any],
) -> str:
    """Merge provided fields into an existing item, located by its identifier."""
    collection = schema.collection(template_of(collection_path))
    if collection is None:
        raise ValueError(f"'{collection_path}' is not a registered collection")
    known = {f.name for f in collection.fields}
    unknown = set(partial_item) - known
    if unknown:
        raise ValueError(
            f"Unknown field(s) for {collection.itemName}: {', '.join(sorted(unknown))}"
        )

    data = json.loads(content_json)
    target = _resolve_list(data, collection_path, schema)
    match = next(
        (item for item in target if str(item.get(collection.identifyBy)) == identifier), None
    )
    if match is None:
        raise ValueError(
            f"No {collection.itemName} found where {collection.identifyBy}='{identifier}'"
        )

    for name, raw in partial_item.items():
        if _is_blank(raw):
            continue
        field = next(f for f in collection.fields if f.name == name)
        match[name] = _coerce_field(field, raw)
    return _dump(data)


def remove_item(
    content_json: str, schema: ContentSchema, collection_path: str, identifier: str
) -> str:
    """Remove an item from a collection, located by its identifier."""
    collection = schema.collection(template_of(collection_path))
    if collection is None:
        raise ValueError(f"'{collection_path}' is not a registered collection")
    data = json.loads(content_json)
    target = _resolve_list(data, collection_path, schema)
    for index, item in enumerate(target):
        if str(item.get(collection.identifyBy)) == identifier:
            del target[index]
            return _dump(data)
    raise ValueError(f"No {collection.itemName} found where {collection.identifyBy}='{identifier}'")


def append_string(content_json: str, schema: ContentSchema, array_path: str, value: str) -> str:
    """Append a plain string to a registered string array."""
    if schema.string_array(template_of(array_path)) is None:
        raise ValueError(f"'{array_path}' is not a registered string array")
    if not value.strip():
        raise ValueError("Cannot append an empty value")
    data = json.loads(content_json)
    target = _resolve_list(data, array_path, schema)
    target.append(value)
    return _dump(data)
