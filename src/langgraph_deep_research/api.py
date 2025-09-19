import os
import logging
import asyncio
import threading
import json
from datetime import datetime
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import uuid
import markdown
import bleach

from langgraph_deep_research.graph import create_agent

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Deep Research API",
    description="A FastAPI-based API for automated deep research using LangGraph and Cerebras.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:8000"],
    allow_credentials=True,
    allow_methods=["GET", "POST", "WebSocket"],
    allow_headers=["Content-Type", "Authorization"],
)

static_files_path = os.path.join(os.path.dirname(__file__), "..", "..", "template")
app.mount("/static", StaticFiles(directory=static_files_path), name="static")

from collections import OrderedDict

# In-memory storage for research history (in production, this would be a database)
MAX_HISTORY_ENTRIES = 100  # Maximum number of research history entries to keep
research_history_lock = threading.Lock()
research_history = OrderedDict()  # Using OrderedDict for LRU behavior

# Store active WebSocket connections for progress updates
active_connections = {}


def get_history(research_id):
    """Get a research history entry by ID."""
    with research_history_lock:
        return research_history.get(research_id)


def add_history_entry(research_id, data):
    """Add a research history entry, evicting old entries if necessary."""
    with research_history_lock:
        # Add the new entry
        research_history[research_id] = data

        # Move to end to mark as most recently used
        research_history.move_to_end(research_id)

        # Evict oldest entries if we exceed the limit
        while len(research_history) > MAX_HISTORY_ENTRIES:
            research_history.popitem(last=False)  # Remove first (oldest) item


def clear_history():
    """Clear all research history entries."""
    with research_history_lock:
        research_history.clear()


class ResearchRequest(BaseModel):
    topic: str = Field(..., description="The research topic to investigate")
    client_id: str = Field(None, description="Client ID for WebSocket progress updates")


class ResearchResponse(BaseModel):
    report: str
    research_id: str


@app.get("/")
async def root():
    html_path = os.path.join(static_files_path, "index.html")
    if not os.path.exists(html_path):
        raise HTTPException(status_code=404, detail="HTML file not found")
    return FileResponse(html_path)


@app.get("/health")
async def health_check():
    return {"status": "healthy", "timestamp": datetime.now()}


def research_generator(topic: str, client_id: str = None):
    """Generator function that yields research updates as they happen."""
    try:
        logger.info(f"Starting research for topic: {topic}")
        agent = create_agent()

        # Send initial progress update
        if client_id and client_id in active_connections:
            asyncio.create_task(
                active_connections[client_id].send_text(
                    json.dumps(
                        {"type": "progress", "message": "Starting research process..."}
                    )
                )
            )

        initial_state = {
            "topic": topic,
        }

        # Use streaming to get updates as they happen
        final_result = None
        for chunk in agent.stream(
            initial_state, stream_mode="updates", config={"recursion_limit": 100}
        ):
            # Process each chunk/update
            if isinstance(chunk, dict):
                # Look for progress updates in the chunk
                if "progress_updates" in chunk:
                    progress_updates = chunk["progress_updates"]
                    if isinstance(progress_updates, list) and len(progress_updates) > 0:
                        latest_update = progress_updates[-1] if progress_updates else ""
                        if client_id and client_id in active_connections:
                            asyncio.create_task(
                                active_connections[client_id].send_text(
                                    json.dumps(
                                        {"type": "progress", "message": latest_update}
                                    )
                                )
                            )

                # Look for research phase information
                if "research_phase" in chunk:
                    phase = chunk["research_phase"]
                    if client_id and client_id in active_connections:
                        asyncio.create_task(
                            active_connections[client_id].send_text(
                                json.dumps({"type": "phase", "phase": phase})
                            )
                        )

                # Keep track of the final result
                if "report" in chunk:
                    final_result = chunk

        # If we didn't get a final result from streaming, invoke directly
        if final_result is None:
            final_result = agent.invoke(initial_state, config={"recursion_limit": 100})

        # Send completion message
        if client_id and client_id in active_connections:
            asyncio.create_task(
                active_connections[client_id].send_text(
                    json.dumps({"type": "complete", "message": "Research completed"})
                )
            )

        yield final_result

    except Exception as e:
        logger.error(f"Error processing research for topic {topic}: {str(e)}")
        if client_id and client_id in active_connections:
            asyncio.create_task(
                active_connections[client_id].send_text(
                    json.dumps({"type": "error", "message": str(e)})
                )
            )
        raise e


@app.post("/research", response_model=ResearchResponse)
async def research(request: ResearchRequest):
    # Check if CEREBRAS_API_KEY is set
    if not os.getenv("CEREBRAS_API_KEY"):
        logger.error("CEREBRAS_API_KEY environment variable is not set.")
        raise HTTPException(
            status_code=500,
            detail="CEREBRAS_API_KEY environment variable is not set. Please configure your Cerebras API key.",
        )

    try:
        logger.info(f"Starting research for topic: {request.topic}")
        agent = create_agent()
        research_id = str(uuid.uuid4())

        initial_state = {
            "topic": request.topic,
        }

        # If client_id is provided, use streaming with progress updates
        if request.client_id:
            final_result = None
            # Use streaming to get updates as they happen
            for chunk in agent.stream(initial_state, stream_mode="updates"):
                # Process each chunk/update
                if isinstance(chunk, dict):
                    # Look for progress updates in the chunk
                    if "progress_updates" in chunk:
                        progress_updates = chunk["progress_updates"]
                        if (
                            isinstance(progress_updates, list)
                            and len(progress_updates) > 0
                        ):
                            latest_update = (
                                progress_updates[-1] if progress_updates else ""
                            )
                            # Send progress update through WebSocket
                            if request.client_id in active_connections:
                                try:
                                    await active_connections[
                                        request.client_id
                                    ].send_text(
                                        json.dumps(
                                            {
                                                "type": "progress",
                                                "message": latest_update,
                                            }
                                        )
                                    )
                                except Exception as e:
                                    logger.error(f"Error sending progress update: {e}")

                    # Look for research phase information
                    if "research_phase" in chunk:
                        phase = chunk["research_phase"]
                        # Send phase update through WebSocket
                        if request.client_id in active_connections:
                            try:
                                await active_connections[request.client_id].send_text(
                                    json.dumps({"type": "phase", "phase": phase})
                                )
                            except Exception as e:
                                logger.error(f"Error sending phase update: {e}")

                    # Keep track of the final result
                    if "report" in chunk:
                        final_result = chunk

            # If we didn't get a final result from streaming, invoke directly
            if final_result is None:
                # Increase recursion limit to prevent GRAPH_RECURSION_LIMIT error
                final_result = agent.invoke(
                    initial_state, config={"recursion_limit": 100}
                )
        else:
            # No client_id provided, use regular invoke
            # Increase recursion limit to prevent GRAPH_RECURSION_LIMIT error
            final_result = agent.invoke(initial_state, config={"recursion_limit": 100})

        # Store research in history
        research_data = {
            "topic": request.topic,
            "report": final_result["report"],
            "timestamp": datetime.now().isoformat(),
            "progress_updates": final_result.get("progress_updates", []),
            "research_history": final_result.get("research_history", []),
            "source_credibility": final_result.get("source_credibility", {}),
            "complexity_score": final_result.get("complexity_score", 0),
            "research_depth": final_result.get("research_depth", "normal"),
        }
        add_history_entry(research_id, research_data)

        logger.info(f"Research completed for topic: {request.topic}")
        return ResearchResponse(report=final_result["report"], research_id=research_id)
    except Exception as e:
        logger.error(f"Error processing research for topic {request.topic}: {str(e)}")
        # Send error through WebSocket if client_id is provided
        if request.client_id and request.client_id in active_connections:
            try:
                await active_connections[request.client_id].send_text(
                    json.dumps({"type": "error", "message": str(e)})
                )
            except Exception as websocket_error:
                logger.error(
                    f"Error sending error update through WebSocket: {websocket_error}"
                )
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/research/{research_id}")
async def get_research(research_id: str):
    """Get a previous research result by ID."""
    research_data = get_history(research_id)
    if research_data is None:
        raise HTTPException(status_code=404, detail="Research not found")
    return research_data


@app.get("/research-history")
async def get_research_history():
    """Get a list of all previous research topics."""
    with research_history_lock:
        return [
            {
                "id": research_id,
                "topic": data["topic"],
                "timestamp": data["timestamp"],
                "complexity_score": data.get("complexity_score", 0),
                "research_depth": data.get("research_depth", "normal"),
            }
            for research_id, data in research_history.items()
        ]


@app.get("/export/{research_id}")
async def export_research(research_id: str, format: str = "markdown"):
    """Export a research report in the specified format."""
    research_data = get_history(research_id)
    if research_data is None:
        raise HTTPException(status_code=404, detail="Research not found")

    if format.lower() == "markdown":
        return Response(
            content=research_data["report"],
            media_type="text/markdown",
            headers={
                "Content-Disposition": f"attachment; filename=research_{research_id}.md"
            },
        )
    elif format.lower() == "html":
        # Define allowed tags and attributes for sanitization
        allowed_tags = [
            "h1",
            "h2",
            "h3",
            "h4",
            "h5",
            "h6",
            "p",
            "br",
            "hr",
            "pre",
            "code",
            "strong",
            "em",
            "u",
            "strike",
            "ol",
            "ul",
            "li",
            "a",
            "img",
            "blockquote",
            "cite",
            "table",
            "thead",
            "tbody",
            "tr",
            "th",
            "td",
        ]

        allowed_attributes = {
            "a": ["href", "title"],
            "img": ["src", "alt", "title", "width", "height"],
            "th": ["align"],
            "td": ["align"],
        }

        # Convert markdown to HTML and sanitize
        raw_html = markdown.markdown(research_data["report"])
        sanitized_html = bleach.clean(
            raw_html, tags=allowed_tags, attributes=allowed_attributes, strip=True
        )

        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Research Report: {research_data["topic"]}</title>
            <meta charset="utf-8">
            <meta name="viewport" content="width=device-width, initial-scale=1">
            <style>
                body {{ font-family: Arial, sans-serif; margin: 40px; line-height: 1.6; }}
                h1, h2, h3 {{ color: #333; }}
                pre {{ background-color: #f4f4f4; padding: 10px; overflow-x: auto; }}
                code {{ font-family: 'Courier New', Courier, monospace; }}
                a {{ color: #007bff; text-decoration: none; }}
                a:hover {{ text-decoration: underline; }}
                ul, ol {{ padding-left: 20px; }}
            </style>
        </head>
        <body>
            {sanitized_html}
        </body>
        </html>
        """

        return Response(
            content=html_content,
            media_type="text/html",
            headers={
                "Content-Disposition": f"attachment; filename=research_{research_id}.html"
            },
        )
    else:
        raise HTTPException(
            status_code=400,
            detail="Unsupported format. Supported formats: markdown, html",
        )


# WebSocket for real-time progress updates
class ConnectionManager:
    def __init__(self):
        self.active_connections: dict[str, WebSocket] = {}
        self._lock = asyncio.Lock()

    async def connect(self, client_id: str, websocket: WebSocket):
        await websocket.accept()
        async with self._lock:
            self.active_connections[client_id] = websocket

    async def disconnect(self, client_id: str):
        async with self._lock:
            if client_id in self.active_connections:
                del self.active_connections[client_id]

    async def send_message(self, client_id: str, message: str):
        async with self._lock:
            if client_id in self.active_connections:
                try:
                    await self.active_connections[client_id].send_text(message)
                except Exception as e:
                    logger.error(
                        f"Error sending message to websocket for client {client_id}: {e}"
                    )
                    del self.active_connections[client_id]

    async def broadcast(self, message: str):
        async with self._lock:
            disconnected_clients = []
            for client_id, websocket in self.active_connections.items():
                try:
                    await websocket.send_text(message)
                except Exception as e:
                    logger.error(
                        f"Error broadcasting message to websocket for client {client_id}: {e}"
                    )
                    disconnected_clients.append(client_id)

            # Remove disconnected clients
            for client_id in disconnected_clients:
                if client_id in self.active_connections:
                    del self.active_connections[client_id]


manager = ConnectionManager()


@app.websocket("/ws/{client_id}")
async def websocket_endpoint(websocket: WebSocket, client_id: str):
    await manager.connect(client_id, websocket)
    # Store the connection globally for progress updates
    active_connections[client_id] = websocket
    try:
        while True:
            data = await websocket.receive_text()
            await manager.send_message(client_id, f"You wrote: {data}")
    except WebSocketDisconnect:
        await manager.disconnect(client_id)
        if client_id in active_connections:
            del active_connections[client_id]
        await manager.broadcast(f"Client {client_id} left the chat")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
