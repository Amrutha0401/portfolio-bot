"""Unit tests for the anchored, single-match code editor.

These lock in the one guardrail the code lane depends on: an edit applies only
when the anchor matches exactly once, and touches nothing else.
"""

from __future__ import annotations

import pytest

from app.agents.code_editor import apply_code_edit

_SAMPLE = """export default function Home() {
  return (
    <h1 className="text-red-500">AMRUTHA</h1>
  );
}
"""


def test_unique_match_is_replaced() -> None:
    updated = apply_code_edit(_SAMPLE, "text-red-500", "text-green-500")
    assert "text-green-500" in updated
    assert "text-red-500" not in updated
    # Everything else is untouched.
    assert updated == _SAMPLE.replace("text-red-500", "text-green-500")


def test_zero_match_raises() -> None:
    with pytest.raises(ValueError, match="not found"):
        apply_code_edit(_SAMPLE, "text-blue-900", "text-green-500")


def test_multiple_match_raises() -> None:
    doubled = _SAMPLE + '\n<p className="text-red-500">x</p>'
    with pytest.raises(ValueError, match="appears 2 times"):
        apply_code_edit(doubled, "text-red-500", "text-green-500")


def test_empty_old_string_raises() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        apply_code_edit(_SAMPLE, "", "x")


def test_noop_replacement_raises() -> None:
    with pytest.raises(ValueError, match="identical"):
        apply_code_edit(_SAMPLE, "text-red-500", "text-red-500")


def test_multiline_anchor_replaced() -> None:
    old = '  return (\n    <h1 className="text-red-500">AMRUTHA</h1>\n  );'
    new = '  return (\n    <h1 className="text-red-500">AMRUTHA P</h1>\n  );'
    updated = apply_code_edit(_SAMPLE, old, new)
    assert "AMRUTHA P" in updated
