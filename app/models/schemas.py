"""Request/response models for the FastAPI routes."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class CommandRequest(BaseModel):
    """A natural-language command sent from the admin chat widget."""

    command: str = Field(
        ...,
        description="Natural language command for the agent",
        examples=["Update my CGPA to 9.0", "List all files in src/content"],
    )
    thread_id: str = Field(
        default="default_thread",
        description="Conversation thread id; used to resume a paused approval",
    )
    file_data: dict[str, Any] | None = Field(
        default=None,
        description="Optional attached file: {name, content (base64), type}",
    )


class CommandResponse(BaseModel):
    """Response returned to the chat widget for a command, reply, or approval."""

    status: str = Field(
        ...,
        description="NEEDS_INPUT | WAITING_CONFIRMATION | PROCESSING | SUCCESS | CANCELLED | ERROR",
    )
    message: str = Field(..., description="Human-readable result, question, or next-step prompt")
    preview_url: str | None = Field(
        default=None, description="Vercel preview URL, set when a change is awaiting approval"
    )


class ReplyRequest(BaseModel):
    """A free-text answer to a clarification question the agent asked."""

    text: str = Field(..., description="The user's answer to the agent's last question")
    thread_id: str = Field(
        default="default_thread", description="Thread id returned by the original /agent/chat call"
    )


class ApproveRequest(BaseModel):
    """Approve or reject a pending edit for a given thread."""

    approved: bool = Field(..., description="True to deploy the pending change, False to cancel it")
    thread_id: str = Field(
        default="default_thread", description="Thread id returned by the original /agent/chat call"
    )
