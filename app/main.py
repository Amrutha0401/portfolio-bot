"""FastAPI app exposing the portfolio GitOps agent to the admin chat widget."""

from __future__ import annotations

from typing import Any

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command
from loguru import logger

from app.agents.workflow import graph
from app.core.config import get_settings
from app.core.logging_setup import configure_logging
from app.core.security import verify_admin
from app.core.tracing import build_langfuse_callbacks
from app.models.schemas import ApproveRequest, CommandRequest, CommandResponse

configure_logging()

settings = get_settings()
app = FastAPI(title=settings.api_title)
_langfuse_callbacks = build_langfuse_callbacks()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _thread_config(thread_id: str) -> RunnableConfig:
    return RunnableConfig(
        configurable={"thread_id": thread_id},
        recursion_limit=50,
        callbacks=_langfuse_callbacks,
    )


def _last_ai_message(events: list[dict[str, Any]]) -> str:
    for event in reversed(events):
        for value in event.values():
            messages = value.get("messages") if isinstance(value, dict) else None
            if messages:
                return str(messages[-1].content)
    return "Processing..."


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness probe."""
    return {"status": "healthy"}


@app.post("/auth/verify", dependencies=[Depends(verify_admin)])
def auth_verify() -> dict[str, str]:
    """Verify the admin secret; a 200 response means the header was valid."""
    return {"status": "ok"}


@app.post("/agent/chat", response_model=CommandResponse, dependencies=[Depends(verify_admin)])
async def agent_chat(request: CommandRequest) -> CommandResponse:
    """Run a natural-language command through the planning agent."""
    config = _thread_config(request.thread_id)
    events: list[dict[str, Any]] = []
    initial_messages: list[BaseMessage] = [HumanMessage(content=request.command)]

    try:
        async for event in graph.astream({"messages": initial_messages}, config=config):
            events.append(event)
    except Exception as exc:
        logger.error("Graph execution error", error=str(exc))
        return CommandResponse(status="ERROR", message=str(exc))

    state = graph.get_state(config)
    next_action = state.values.get("next_action")
    preview_url = state.values.get("preview_url")

    if next_action == "await_approval":
        return CommandResponse(
            status="WAITING_CONFIRMATION",
            message=f"Preview: {preview_url}. Approve to deploy or reject to cancel.",
            preview_url=preview_url,
        )

    return CommandResponse(status="PROCESSING", message=_last_ai_message(events))


@app.post("/agent/approve", response_model=CommandResponse, dependencies=[Depends(verify_admin)])
async def agent_approve(request: ApproveRequest) -> CommandResponse:
    """Resume a paused approval with the human's yes/no decision."""
    config = _thread_config(request.thread_id)
    resume_value = "yes" if request.approved else "no"
    events: list[dict[str, Any]] = []

    try:
        async for event in graph.astream(Command(resume=resume_value), config=config):
            events.append(event)
    except Exception as exc:
        logger.error("Graph resume error", error=str(exc))
        return CommandResponse(status="ERROR", message=str(exc))

    return CommandResponse(
        status="SUCCESS" if request.approved else "CANCELLED",
        message=_last_ai_message(events),
    )
