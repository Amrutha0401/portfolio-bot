from fastapi import FastAPI, Body
from fastapi.middleware.cors import CORSMiddleware
from app.core.config import settings
from langchain_core.messages import HumanMessage
from app.agents.workflow import graph
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title=settings.API_TITLE)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/agent/chat")
async def agent_chat(
    message: str = Body(..., embed=True),
    thread_id: str = Body("default_thread", embed=True),
):
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 50}

    final_msg = "Processing..."

    # STREAM THE WORKFLOW
    try:
        async for event in graph.astream({"messages": [HumanMessage(content=message)]}, config=config):
            for _, value in event.items():
                if "messages" in value:
                    final_msg = value["messages"][-1].content
    except Exception as e:
        logger.error("Graph execution error: %s", e)
        return {"status": "ERROR", "message": str(e)}

    # CHECK STATE AFTER EXECUTION
    state = graph.get_state(config)
    next_action = state.values.get("next_action")
    preview_url = state.values.get("preview_url")

    if next_action == "await_approval":
        return {
            "status": "WAITING_CONFIRMATION",
            "message": f"Preview: {preview_url}. Type YES to deploy or NO to cancel.",
            "preview_url": preview_url,
        }

    return {"status": "PROCESSING", "message": final_msg}


@app.post("/agent/approve")
async def agent_approve(
    approved: bool = Body(..., embed=True),
    thread_id: str = Body("default_thread", embed=True),
):
    decision = "yes" if approved else "no"
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 50}

    final_msg = "Processing..."

    try:
        async for event in graph.astream({"messages": [HumanMessage(content=decision)]}, config=config):
            for _, value in event.items():
                if "messages" in value:
                    final_msg = value["messages"][-1].content
    except Exception as e:
        return {"status": "ERROR", "message": str(e)}

    return {
        "status": "SUCCESS" if approved else "CANCELLED",
        "message": final_msg,
    }

