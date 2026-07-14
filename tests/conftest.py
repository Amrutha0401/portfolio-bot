"""Shared pytest fixtures for the portfolio-bot test suite."""

from __future__ import annotations

import json

import pytest


@pytest.fixture
def sample_manifest_json() -> str:
    """A small content-manifest.json fixture covering the previously-buggy fields."""
    return json.dumps(
        {
            "file": "src/content/site-content.json",
            "fields": [
                {"path": "hero.tagline", "type": "string"},
                {
                    "path": "education.entries[0].cgpa",
                    "type": "string",
                    "format": "decimal-string",
                    "description": "CGPA out of 10",
                },
                {"path": "education.entries[0].degree", "type": "string"},
                {"path": "about.blocks[0].body", "type": "string"},
            ],
        }
    )


@pytest.fixture
def sample_content_json() -> str:
    """A small site-content.json fixture with one entry per manifest field above."""
    return json.dumps(
        {
            "hero": {"tagline": "Building intelligent real-time AI systems"},
            "education": {
                "entries": [
                    {
                        "institution": "Vellore Institute of Technology, Chennai",
                        "degree": "B.Tech - Computer Science and Engineering",
                        "period": "2022-2026",
                        "cgpa": "8.71",
                    }
                ]
            },
            "about": {"blocks": [{"heading": "Overview", "body": "Some overview text."}]},
        },
        indent=2,
    )
