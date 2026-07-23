"""Shared pytest fixtures for the portfolio-bot test suite."""

from __future__ import annotations

import json

import pytest


@pytest.fixture
def sample_schema_json() -> str:
    """A content-schema.json fixture exercising collections, nesting, ints, autos, string arrays."""
    return json.dumps(
        {
            "file": "src/content/site-content.json",
            "scalarFields": [
                {"path": "hero.tagline", "type": "string"},
                {"path": "education.entries[0].cgpa", "type": "string", "format": "decimal-string"},
            ],
            "collections": [
                {
                    "path": "projects",
                    "itemName": "project",
                    "identifyBy": "title",
                    "fields": [
                        {"name": "title", "type": "string", "required": True},
                        {"name": "short", "type": "string", "required": True},
                        {"name": "techStack", "type": "string", "required": True},
                        {"name": "whatIBuilt", "type": "string", "required": True},
                        {
                            "name": "liveUrl",
                            "type": "string",
                            "required": False,
                            "format": "url-or-empty",
                            "default": "",
                        },
                    ],
                },
                {
                    "path": "experiences",
                    "itemName": "experience",
                    "identifyBy": "company",
                    "fields": [
                        {"name": "id", "type": "string", "auto": "slug", "from": "company"},
                        {"name": "company", "type": "string", "required": True},
                        {"name": "role", "type": "string", "required": True},
                    ],
                },
                {
                    "path": "skillCategories",
                    "itemName": "skill category",
                    "identifyBy": "name",
                    "fields": [
                        {"name": "name", "type": "string", "required": True},
                        {"name": "description", "type": "string", "required": True},
                    ],
                    "itemDefaults": {"skills": []},
                },
                {
                    "path": "skillCategories[].skills",
                    "itemName": "skill",
                    "identifyBy": "name",
                    "fields": [
                        {"name": "name", "type": "string", "required": True},
                        {"name": "rating", "type": "integer", "required": True, "min": 1, "max": 5},
                        {"name": "note", "type": "string", "required": True},
                    ],
                },
            ],
            "stringArrays": [{"path": "about.focusAreas", "itemName": "focus area"}],
            "assets": [
                {
                    "field": "hero.resumeUrl",
                    "kind": "pdf",
                    "storeDir": "public",
                    "extensions": [".pdf"],
                }
            ],
            "codeFiles": [{"path": "src/app/page.tsx", "description": "The page component."}],
        }
    )


@pytest.fixture
def sample_full_content_json() -> str:
    """A site-content.json fixture matching sample_schema_json's collections."""
    return json.dumps(
        {
            "hero": {"tagline": "Old tagline", "resumeUrl": "/old.pdf"},
            "education": {"entries": [{"cgpa": "8.71"}]},
            "about": {"focusAreas": ["Computer Vision", "Deep Learning"]},
            "projects": [
                {
                    "title": "Fake News Detector",
                    "short": "DistilBERT detector.",
                    "techStack": "DistilBERT",
                    "whatIBuilt": "Fine-tuned DistilBERT.",
                    "liveUrl": "",
                }
            ],
            "experiences": [
                {"id": "defect-scanner", "company": "Defect Scanner", "role": "AI Intern"}
            ],
            "skillCategories": [
                {
                    "name": "Programming",
                    "description": "Languages I use.",
                    "skills": [{"name": "Python", "rating": 5, "note": "Primary language."}],
                }
            ],
        },
        indent=2,
    )
