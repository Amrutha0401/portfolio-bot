"""Loads prompt templates from prompts/*.yaml, so they can be edited without touching code."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

_PROMPTS_DIR = Path(__file__).resolve().parent.parent.parent / "prompts"


@lru_cache
def load_prompt(name: str) -> str:
    """Load the `template` field from `prompts/<name>.yaml`.

    Args:
        name: Prompt file stem, e.g. "planner_system" for prompts/planner_system.yaml.

    Returns:
        The raw template string, still containing `{placeholder}` tokens for `.format()`.
    """
    path = _PROMPTS_DIR / f"{name}.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return str(data["template"])
