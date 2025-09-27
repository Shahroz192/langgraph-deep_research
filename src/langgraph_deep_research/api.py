import os
import logging
import threading
from datetime import datetime
import asyncio
import json
from queue import Queue
from fastapi.responses import StreamingResponse
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import uuid
import markdown
import bleach

from langgraph_deep_research.graph import create_agent

logger = logging.getLogger(__name__)

# --- Queue for logging ---
log_queue = Queue()


class QueueHandler(logging.Handler):
    def emit(self, record):
        log_queue.put(self.format(record))


# Add the handler to the root logger
root_logger = logging.getLogger()
root_logger.addHandler(QueueHandler())


app = FastAPI(
    title="Deep Research API",
    description="A FastAPI-based API for automated deep research using LangGraph and Cerebras.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:8000"],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization"],
)

# --- Static files ---
static_dir = os.path.join(os.path.dirname(__file__), "..", "..", "static")
template_dir = os.path.join(os.path.dirname(__file__), "..", "..", "template")

app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.get("/")
async def root():
    return FileResponse(os.path.join(template_dir, "index.html"))


from collections import OrderedDict

# In-memory storage for research history (in production, this would be a database)
MAX_HISTORY_ENTRIES = 100  # Maximum number of research history entries to keep
research_history_lock = threading.Lock()
research_history = OrderedDict()  # Using OrderedDict for LRU behavior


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


@app.get("/health")
async def health_check():
    return {"status": "healthy", "timestamp": datetime.now()}


@app.post("/research")
async def research(request: ResearchRequest):
    # Check if CEREBRAS_API_KEY is set
    if not os.getenv("CEREBRAS_API_KEY"):
        logger.error("CEREBRAS_API_KEY environment variable is not set.")
        raise HTTPException(
            status_code=500,
            detail="CEREBRAS_API_KEY environment variable is not set. Please configure your Cerebras API key.",
        )

    research_id = str(uuid.uuid4())

    async def research_stream():
        # --- Create a queue for this specific request ---
        log_queue = asyncio.Queue()

        # --- Custom handler for this request ---
        class RequestHandler(logging.Handler):
            def emit(self, record):
                log_queue.put_nowait(self.format(record))

        # --- Add the handler to the root logger ---
        root_logger = logging.getLogger()
        handler = RequestHandler()
        root_logger.addHandler(handler)

        def run_research():
            try:
                logger.info(f"Starting research for topic: {request.topic}")
                agent = create_agent()

                initial_state = {
                    "topic": request.topic,
                }

                # Run the agent to get the final result
                final_result = agent.invoke(
                    initial_state, config={"recursion_limit": 100}
                )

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
                # --- Send the final report ---
                report_data = {"report": final_result["report"]}
                log_queue.put_nowait(
                    f"event: report\ndata: {json.dumps(report_data)}\n\n"
                )

            except Exception as e:
                logger.error(
                    f"Error processing research for topic {request.topic}: {str(e)}"
                )
                error_data = {"error": str(e)}
                log_queue.put_nowait(
                    f"event: error\ndata: {json.dumps(error_data)}\n\n"
                )
            finally:
                # --- Signal the end of the stream ---
                log_queue.put_nowait(None)
                # --- Remove the handler ---
                root_logger.removeHandler(handler)

        # --- Run the research in a background thread ---
        threading.Thread(target=run_research).start()

        # --- Stream the logs ---
        while True:
            log_message = await log_queue.get()
            if log_message is None:
                break
            if "event:" in log_message:
                yield log_message
            else:
                log_data = {"log": log_message}
                yield f"event: log\ndata: {json.dumps(log_data)}\n\n"
            await asyncio.sleep(0.1)

    return StreamingResponse(research_stream(), media_type="text/event-stream")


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


def main():
    import uvicorn

    uvicorn.run(
        "langgraph_deep_research.api:app", host="0.0.0.0", port=8000, reload=True
    )


if __name__ == "__main__":
    main()