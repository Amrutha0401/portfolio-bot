"""FastAPI app exposing the portfolio GitOps agent to the admin chat widget.

Three resume-capable entry points share one graph, distinguished only by what
value they feed back in: /agent/chat starts a run; /agent/reply resumes a
clarification pause with the user's free-text answer; /agent/approve resumes an
approval pause with yes/no. All three read the paused state the same way.
"""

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
from app.models.schemas import ApproveRequest, CommandRequest, CommandResponse, ReplyRequest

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


def _run_response(config: RunnableConfig, events: list[dict[str, Any]]) -> CommandResponse:
    """Translate the paused/finished graph state into a widget response."""
    values = graph.get_state(config).values
    next_action = values.get("next_action")

    if next_action == "await_clarify":
        return CommandResponse(
            status="NEEDS_INPUT",
            message=values.get("clarify_question") or "Could you give me more detail?",
        )
    if next_action == "await_approval":
        preview_url = values.get("preview_url")
        return CommandResponse(
            status="WAITING_CONFIRMATION",
            message=f"{_last_ai_message(events)}\n\nApprove to deploy or reject to cancel.",
            preview_url=preview_url,
        )
    return CommandResponse(status="PROCESSING", message=_last_ai_message(events))


async def _drive(config: RunnableConfig, graph_input: Any) -> CommandResponse:  # noqa: ANN401
    """Stream the graph from an input (initial state or a resume Command) and summarize."""
    events: list[dict[str, Any]] = []
    try:
        async for event in graph.astream(graph_input, config=config):
            events.append(event)
    except Exception as exc:  # surfaced to the caller as a structured error
        logger.error("Graph execution error", error=str(exc))
        return CommandResponse(status="ERROR", message=str(exc))
    return _run_response(config, events)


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
    """Start a run from a natural-language command (with an optional attachment)."""
    config = _thread_config(request.thread_id)
    initial_messages: list[BaseMessage] = [HumanMessage(content=request.command)]
    attachment = request.file_data.model_dump() if request.file_data else None
    return await _drive(config, {"messages": initial_messages, "attachment": attachment})


@app.post("/agent/reply", response_model=CommandResponse, dependencies=[Depends(verify_admin)])
async def agent_reply(request: ReplyRequest) -> CommandResponse:
    """Resume a clarification pause with the user's free-text answer."""
    config = _thread_config(request.thread_id)
    return await _drive(config, Command(resume=request.text))


@app.post("/agent/approve", response_model=CommandResponse, dependencies=[Depends(verify_admin)])
async def agent_approve(request: ApproveRequest) -> CommandResponse:
    """Resume an approval pause with the human's yes/no decision."""
    config = _thread_config(request.thread_id)
    response = await _drive(config, Command(resume="yes" if request.approved else "no"))
    if response.status == "PROCESSING":
        response.status = "SUCCESS" if request.approved else "CANCELLED"
    return response
