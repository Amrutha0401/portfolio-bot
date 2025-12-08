from fastapi import FastAPI, HTTPException, Body, Header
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

# ------------------ AGENT WORKFLOW ENDPOINT ------------------

@app.post("/agent/chat")
async def agent_chat(
    message: str = Body(..., embed=True), 
    thread_id: str = Body("default_thread", embed=True)
):
    # Increased recursion limit to handle complex retries if needed
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 50}
    
    final_response = "Processing..."
    
    # Run the graph
    try:
        async for event in graph.astream({"messages": [HumanMessage(content=message)]}, config=config):
            for key, value in event.items():
                if "messages" in value:
                    final_response = value["messages"][-1].content
    except Exception as e:
        logger.error(f"Graph execution error: {e}")
        return {"status": "ERROR", "message": str(e)}

    # Check State for Confirmation Interrupt
    state = graph.get_state(config)
    
    if state.next and "deployer" in state.next:
        preview_url = state.values.get("preview_url", "No URL generated")
        return {
            "status": "WAITING_CONFIRMATION",
            "message": f"Tests Passed! Preview: {preview_url}. Type 'yes' to deploy.",
            "preview_url": preview_url
        }
    
    return {
        "status": "PROCESSING", 
        "message": final_response
    }

@app.post("/agent/approve")
async def agent_approve(
    approved: bool = Body(..., embed=True),
    thread_id: str = Body("default_thread", embed=True)
):
    config = {"configurable": {"thread_id": thread_id}}
    state = graph.get_state(config)

    # Ensure we are actually waiting for deployment
    if not state.next or "deployer" not in state.next:
        return {"status": "ERROR", "message": "No deployment pending approval."}

    if approved:
        # Resume the graph
        async for event in graph.astream(None, config=config):
            logger.info(f"Deployment Event: {event}")
        return {"status": "SUCCESS", "message": "Deployment merged."}
    else:
        return {"status": "CANCELLED", "message": "Deployment cancelled."}
