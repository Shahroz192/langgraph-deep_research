import os
import re
import logging
import threading
from datetime import datetime
import asyncio
import json
from html import escape
from fastapi.responses import StreamingResponse, FileResponse, Response
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
import uuid
import markdown
import bleach
from collections import OrderedDict

from langgraph_deep_research.graph import create_agent, get_research_config
from langgraph_deep_research.config import config
from langgraph_deep_research.llm_config import configured_llm_backends

logger = logging.getLogger(__name__)


def get_recursion_limit() -> int:
    """
    Get the recursion limit from the centralized config.
    Can be overridden via MAX_RECURSION_LIMIT env var.
    """
    return max(1, config.MAX_RECURSION_LIMIT)


app = FastAPI(
    title="Deep Research API",
    description="A FastAPI-based API for automated deep research using LangGraph and Cerebras.",
    version="1.0.0",
)

# Initialize rate limiter
limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# Configure CORS with environment variable support
_raw_origins = os.getenv(
    "ALLOWED_ORIGINS",
    "http://localhost:3000,http://localhost:8000",
)
allowed_origins = [o.strip() for o in _raw_origins.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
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
    topic: str = Field(..., min_length=1, max_length=500, description="The research topic to investigate")


@app.get("/health")
async def health_check():
    return {"status": "healthy", "timestamp": datetime.now()}


@app.post("/research")
@limiter.limit("5/minute")
async def research(request: Request, research_request: ResearchRequest):
    if not configured_llm_backends():
        logger.error("No supported LLM backend is configured")
        raise HTTPException(
            status_code=500,
            detail="Configure KILO_API_KEY or GOOGLE_API_KEY before starting research.",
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

        num_articles_seen = 0
        num_papers_seen = 0

        def run_research():
            nonlocal num_articles_seen, num_papers_seen
            try:
                logger.info(f"Starting research for topic: {research_request.topic}")
                agent = create_agent()

                research_config = get_research_config("normal", 5, 0.1)
                initial_state = {
                    "topic": research_request.topic,
                    **research_config,
                }

                recursion_limit = get_recursion_limit()

                # Stream graph execution for real-time events.
                # "updates" drives the live event feed; "values" snapshots let us
                # persist the accumulated final state — the last update delta only
                # contains keys its node returned, not the full state.
                final_state = None
                for mode, event in agent.stream(
                    initial_state,
                    config={"recursion_limit": recursion_limit},
                    stream_mode=["updates", "values"],
                ):
                    if mode == "values":
                        final_state = event
                        continue
                    for node_name, output in event.items():
                        # Detect new web articles found
                        articles = output.get("articles", {})
                        if articles and isinstance(articles, dict):
                            new_articles = []
                            for url, data in articles.items():
                                title = ""
                                if isinstance(data, dict):
                                    title = data.get("title", "") or data.get("content", "")[:80]
                                new_articles.append({
                                    "url": url,
                                    "title": title[:120],
                                    "source": url.split("/")[2] if "//" in url else url,
                                })
                            if new_articles and len(new_articles) > num_articles_seen:
                                batch = new_articles[num_articles_seen:]
                                num_articles_seen = len(new_articles)
                                log_queue.put_nowait(
                                    f"event: articles\ndata: {json.dumps(batch)}\n\n"
                                )

                        # Detect new academic papers found
                        papers = output.get("academic_papers", [])
                        if papers and len(papers) > num_papers_seen:
                            batch = papers[num_papers_seen:]
                            num_papers_seen = len(papers)
                            for p in batch:
                                log_queue.put_nowait(
                                    f"event: paper\ndata: {json.dumps({
                                        'id': p.get('id', ''),
                                        'title': p.get('title', '')[:120],
                                        'authors': p.get('authors', [])[:3],
                                        'source': p.get('source', 'arxiv'),
                                        'year': str(p.get('published', ''))[:4] if p.get('published') else '',
                                    })}\n\n"
                                )

                        # Detect newly extracted/analyzed papers
                        analyses = output.get("paper_analyses", {})
                        if analyses and isinstance(analyses, dict):
                            for pid, analysis in analyses.items():
                                log_queue.put_nowait(
                                    f"event: pdf_extracted\ndata: {json.dumps({
                                        'id': pid,
                                        'title': analysis.get('title', '')[:120],
                                        'authors': analysis.get('authors', [])[:3],
                                        'methodology': analysis.get('methodology', ''),
                                        'pages': analysis.get('pages', 0),
                                        'chunks': analysis.get('chunks_count', 0),
                                    })}\n\n"
                                )

                # A missing report means the graph failed. Rerunning the graph here
                # would duplicate searches, provider calls, and side effects.
                if not final_state or not final_state.get("report"):
                    raise RuntimeError("Research graph ended without a report")

                # Store research in history. Fields must come from the full final
                # state; nodes like verify_citations return narrow deltas that
                # would silently default every other field to empty.
                research_data = {
                    "topic": research_request.topic,
                    "report": final_state["report"],
                    "timestamp": datetime.now().isoformat(),
                    "research_history": final_state.get("research_history", []),
                    "source_credibility": final_state.get("source_credibility", {}),
                    "research_depth": final_state.get("research_depth", "normal"),
                }
                add_history_entry(research_id, research_data)

                logger.info(f"Research completed for topic: {research_request.topic}")
                report_data = {"report": research_data["report"]}

                log_queue.put_nowait(
                    f"event: report\ndata: {json.dumps(report_data)}\n\n"
                )

            except Exception as e:
                logger.error(
                    f"Error processing research for topic {research_request.topic}: {str(e)}"
                )
                error_data = {"error": str(e)}
                log_queue.put_nowait(
                    f"event: error\ndata: {json.dumps(error_data)}\n\n"
                )
            finally:
                log_queue.put_nowait(None)
                root_logger.removeHandler(handler)

        # --- Run the research in a background thread ---
        threading.Thread(target=run_research).start()

        # --- Stream the logs ---
        while True:
            try:
                log_message = await asyncio.wait_for(log_queue.get(), timeout=10)
            except asyncio.TimeoutError:
                yield "event: heartbeat\ndata: {}\n\n"
                continue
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
    # Validate research_id format to prevent path traversal
    if not re.match(r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$', research_id):
        raise HTTPException(status_code=400, detail="Invalid research ID format")
    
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
                "research_depth": data.get("research_depth", "normal"),
            }
            for research_id, data in research_history.items()
        ]


@app.get("/export/{research_id}")
async def export_research(research_id: str, format: str = "markdown"):
    """Export a research report in the specified format."""
    # Validate research_id format to prevent path traversal
    if not re.match(r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$', research_id):
        raise HTTPException(status_code=400, detail="Invalid research ID format")
    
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
            "div",
            "table",
            "thead",
            "tbody",
            "tr",
            "th",
            "td",
        ]

        # class on <code> carries the figure language (language-mermaid, ...)
        # that the client-side renderers key on.
        allowed_attributes = {
            "a": ["href", "title", "id"],
            "code": ["class"],
            "div": ["id", "class"],
            "img": ["src", "alt", "title", "width", "height"],
            "th": ["align"],
            "td": ["align"],
        }

        # fenced_code: mermaid figures ship as ``` blocks in the markdown
        raw_html = markdown.markdown(research_data["report"], extensions=["fenced_code"])
        sanitized_html = bleach.clean(
            raw_html, tags=allowed_tags, attributes=allowed_attributes, strip=True
        )

        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Research Report: {escape(str(research_data["topic"]))}</title>
            <meta charset="utf-8">
            <meta name="viewport" content="width=device-width, initial-scale=1">
            <style>
                body {{ font-family: Arial, sans-serif; margin: 40px; line-height: 1.6; }}
                h1, h2, h3 {{ color: #333; }}
                pre {{ background-color: #f4f4f4; padding: 10px; overflow-x: auto; }}
                code {{ font-family: 'Courier New', Courier, monospace; }}
                a {{ color: #007bff; text-decoration: none; }}
                a:hover {{ text-decoration: underline; }}
                .cited-evidence {{ margin: 14px 0; }}
                .cited-evidence:target {{ outline: 2px solid #007bff; border-radius: 6px; }}
                .cited-evidence blockquote {{ margin: 4px 0 0; padding: 6px 12px; border-left: 3px solid #ccc; color: #444; }}
                ul, ol {{ padding-left: 20px; }}
            </style>
            <script src="https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.min.js"></script>
            <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
            <script src="https://unpkg.com/smiles-drawer@2.0.3/dist/smiles-drawer.min.js"></script>
            <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
            <script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
            <script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"></script>
        </head>
        <body>
            {sanitized_html}
            <script>
                (function() {{
                    if (window.mermaid) {{
                        mermaid.initialize({{ startOnLoad: false, securityLevel: "strict" }});
                        mermaid.run({{ querySelector: "code.language-mermaid" }});
                    }}
                    if (window.Chart) {{
                        document.querySelectorAll("code.language-chart").forEach(function(el) {{
                            try {{
                                var spec = JSON.parse(el.textContent);
                                var canvas = document.createElement("canvas");
                                el.replaceWith(canvas);
                                new Chart(canvas, {{
                                    type: "bar",
                                    data: {{
                                        labels: spec.labels,
                                        datasets: spec.series.map(function(s) {{
                                            return {{ label: s.name, data: s.data }};
                                        }}),
                                    }},
                                }});
                            }} catch (e) {{ console.warn("Chart rendering failed:", e); }}
                        }});
                    }}
                    if (window.SmilesDrawer) {{
                        var drawer = new SmilesDrawer.SmiDrawer();
                        document.querySelectorAll("code.language-smiles").forEach(function(el) {{
                            var div = document.createElement("div");
                            div.className = "smiles";
                            div.dataset.smiles = el.textContent;
                            el.replaceWith(div);
                            drawer.draw(div.dataset.smiles, div);
                        }});
                    }}
                    if (window.renderMathInElement) {{
                        renderMathInElement(document.body, {{
                            delimiters: [
                                {{ left: "$$", right: "$$", display: true }},
                                {{ left: "$", right: "$", display: false }},
                            ],
                        }});
                    }}
                }})();
            </script>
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
