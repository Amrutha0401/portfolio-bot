"""The context builder: assembles the planner's prompt inputs from graph state.

This is the project's context-engineering core. Rather than dumping the whole
site-content.json and hoping the model infers what's editable, it hands the
planner a curated, minimal slice each turn: the editable-surface catalog (from
content-schema.json), the *identifiers* of existing items (so edits/removes can
target them) without their full bodies, any in-progress edit's collected slots,
and whether a file is attached. Pure functions (no I/O) so the graph fetches +
caches into state and this module only renders — which keeps it unit-testable.
"""

from __future__ import annotations

import json
from typing import Any

from app.agents.content_editor import Collection, ContentSchema


def _fmt_fields(collection: Collection) -> str:
    required = [f.name for f in collection.fields if f.required and f.auto is None]
    optional = [f.name for f in collection.fields if not f.required and f.auto is None]
    ranged = {f.name: (f.min, f.max) for f in collection.fields if f.min is not None}
    req = ", ".join(f"{n}({ranged[n][0]}-{ranged[n][1]})" if n in ranged else n for n in required)
    parts = [f"required: {req or '(none)'}"]
    if optional:
        parts.append(f"optional: {', '.join(optional)}")
    return "; ".join(parts)


def render_schema(schema: ContentSchema) -> str:
    """Render the editable-surface catalog the planner must target verbatim."""
    lines: list[str] = ["SCALAR FIELDS  (operation 'set', use target_field + value):"]
    for field in schema.scalarFields:
        fmt = f" [{field.format}]" if field.format else ""
        lines.append(f"  - {field.path}{fmt}: {field.description}")

    lines.append("")
    lines.append(
        "COLLECTIONS  (operations add_item / edit_item / remove_item, use collection_path; "
        "put field values in `item`):"
    )
    for collection in schema.collections:
        nested = "[]" in collection.path
        target_hint = (
            f"  (nested: address as {collection.path.replace('[]', '[<parent>]')})"
            if nested
            else ""
        )
        lines.append(
            f"  - {collection.path}  — a {collection.itemName}, "
            f"identify items by '{collection.identifyBy}'{target_hint}"
        )
        lines.append(f"      {_fmt_fields(collection)}")

    if schema.stringArrays:
        lines.append("")
        lines.append("STRING ARRAYS  (operation 'append_string', use array_path + value):")
        for arr in schema.stringArrays:
            lines.append(f"  - {arr.path}: {arr.itemName}")

    if schema.assets:
        lines.append("")
        lines.append(
            "ASSETS  (operation 'set_asset', use asset_field; the FILE comes from the user's "
            "attachment, never invent a path):"
        )
        for asset in schema.assets:
            lines.append(f"  - {asset.field} [{asset.kind}]: {asset.description}")
    return "\n".join(lines)


def _identifiers(items: list[Any], identify_by: str) -> str:
    names = [str(i.get(identify_by)) for i in items if isinstance(i, dict)]
    return ", ".join(f'"{n}"' for n in names) if names else "(none yet)"


def render_content_summary(content_json: str, schema: ContentSchema) -> str:
    """List existing item identifiers + current scalar values (bodies omitted to save tokens)."""
    try:
        data = json.loads(content_json)
    except (json.JSONDecodeError, TypeError):
        return "(current content unavailable)"

    lines: list[str] = ["EXISTING ITEMS (target these exact identifiers for edit/remove):"]
    for collection in schema.collections:
        if "[]" in collection.path:
            continue  # nested collections listed under their parent below
        node = _dig(data, collection.path)
        if isinstance(node, list):
            lines.append(f"  - {collection.path}: {_identifiers(node, collection.identifyBy)}")

    # Nested skills, listed per parent category.
    categories = _dig(data, "skillCategories")
    if isinstance(categories, list):
        for cat in categories:
            if isinstance(cat, dict) and isinstance(cat.get("skills"), list):
                lines.append(
                    f"      {cat.get('name')}.skills: {_identifiers(cat['skills'], 'name')}"
                )

    lines.append("")
    lines.append("CURRENT SCALAR VALUES:")
    for field in schema.scalarFields:
        value = _dig_path(data, field.path)
        lines.append(f"  - {field.path}: {json.dumps(value, ensure_ascii=False)}")
    return "\n".join(lines)


def _dig(data: Any, key: str) -> Any:  # noqa: ANN401 - parsed JSON
    return data.get(key) if isinstance(data, dict) else None


def _dig_path(data: Any, path: str) -> Any:  # noqa: ANN401 - parsed JSON
    """Best-effort navigation of a dotted/indexed scalar path for display only."""
    import re

    node = data
    try:
        for name, index in re.findall(r"([^.\[\]]+)|\[(\d+)\]", path):
            node = node[name] if name else node[int(index)]
        return node
    except (KeyError, IndexError, TypeError):
        return None


def render_pending(state: dict[str, Any]) -> str:
    """Describe an in-progress edit so the planner merges the user's answer into it."""
    operation = state.get("pending_operation")
    if not operation:
        return "(no edit in progress — this is a fresh request)"
    collected = state.get("pending_item") or {}
    missing = state.get("missing_required") or []
    target = state.get("pending_collection_path") or state.get("pending_target") or ""
    return (
        f"AN EDIT IS IN PROGRESS. operation={operation} on '{target}'.\n"
        f"  Already collected: {json.dumps(collected, ensure_ascii=False) or '{}'}\n"
        f"  The user was just asked for: {', '.join(missing) or '(nothing)'}\n"
        "  Their latest message answers these. Re-propose the SAME operation on the SAME target, "
        "with `item` containing the previously-collected fields PLUS the new answers."
    )


def render_attachment(state: dict[str, Any]) -> str:
    """Tell the planner whether a file is attached this turn."""
    attachment = state.get("attachment")
    if not attachment:
        return "(no file attached this turn)"
    return (
        f"A FILE IS ATTACHED this turn: name={attachment.get('name')}, "
        f"type={attachment.get('type')}. "
        "Use a 'set_asset' operation if the user wants it as their resume/photo."
    )


def build_planner_context(
    schema: ContentSchema, content_json: str, state: dict[str, Any]
) -> dict[str, str]:
    """Assemble every placeholder the planner prompt needs from cached state."""
    return {
        "schema": render_schema(schema),
        "current_content": render_content_summary(content_json, schema),
        "pending": render_pending(state),
        "attachment": render_attachment(state),
        "repo_structure": state.get("repo_structure") or "(none fetched)",
        "file_content": (state.get("file_content") or "(none fetched)")[:4000],
    }
