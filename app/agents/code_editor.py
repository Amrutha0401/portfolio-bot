"""Anchored, single-match editing of real source files (the Category-2 code lane).

Unlike content edits — which are structural JSON operations — a design/layout
change means rewriting actual component code, for which there is no schema to
validate against. The safety model is therefore different and rests on one
deterministic guardrail: the agent supplies an exact `old_string` and its
`new_string`, and the edit is applied *only* if `old_string` occurs exactly
once in the file. Zero matches (the model misremembered the code) or multiple
matches (ambiguous target) are hard rejections — this is precisely the
"didn't match / matched the wrong place" failure that a free-text find/replace
caused in the original bot, now caught in code rather than shipped.
"""

from __future__ import annotations


def apply_code_edit(file_content: str, old_string: str, new_string: str) -> str:
    """Replace the single occurrence of `old_string` with `new_string`.

    Args:
        file_content: The current full text of the file.
        old_string: The exact snippet to replace; must occur exactly once.
        new_string: Its replacement.

    Returns:
        The full file text with the one occurrence replaced.

    Raises:
        ValueError: If `old_string` is empty, identical to `new_string`, or does
            not occur exactly once in `file_content`.
    """
    if not old_string:
        raise ValueError("old_string must not be empty")
    if old_string == new_string:
        raise ValueError("old_string and new_string are identical — nothing to change")

    occurrences = file_content.count(old_string)
    if occurrences == 0:
        raise ValueError(
            "old_string was not found in the file — re-read the file and copy the exact text"
        )
    if occurrences > 1:
        raise ValueError(
            f"old_string appears {occurrences} times; include more surrounding context "
            "so it matches exactly one location"
        )
    return file_content.replace(old_string, new_string)
