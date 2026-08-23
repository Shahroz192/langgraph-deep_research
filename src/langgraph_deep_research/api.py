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
import requests
from collections import OrderedDict

from langchain_core.callbacks import BaseCallbackHandler
from langgraph_deep_research.graph import create_agent, get_research_config
from langgraph_deep_research.config import config
from langgraph_deep_research.llm_config import configured_llm_backends, GEMINI_MODEL
from langgraph_deep_research.tools import scrape, is_safe_url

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

limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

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

static_dir = os.path.join(os.path.dirname(__file__), "..", "..", "static")
template_dir = os.path.join(os.path.dirname(__file__), "..", "..", "template")

app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.get("/")
async def root():
    return FileResponse(os.path.join(template_dir, "index.html"))


# In-memory only; not persisted across restarts.
MAX_HISTORY_ENTRIES = 100
research_history_lock = threading.Lock()
research_history = OrderedDict()


def get_history(research_id):
    """Get a research history entry by ID."""
    with research_history_lock:
        return research_history.get(research_id)


def add_history_entry(research_id, data):
    """Add a research history entry, evicting old entries if necessary."""
    with research_history_lock:
        research_history[research_id] = data
        research_history.move_to_end(research_id)

        while len(research_history) > MAX_HISTORY_ENTRIES:
            research_history.popitem(last=False)


def clear_history():
    """Clear all research history entries."""
    with research_history_lock:
        research_history.clear()


class ResearchRequest(BaseModel):
    topic: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="The research topic to investigate",
    )


@app.get("/health")
async def health_check():
    return {"status": "healthy", "timestamp": datetime.now()}


_MODEL_IDS = {"kilo": config.KILO_MODEL, "gemini": GEMINI_MODEL}


# Only the report draft streams to the UI; other LLM calls are internal.
_STREAM_NODE = "generate_report_draft"

_THOUGHT_TYPES = {"thinking", "reasoning"}


# Live runs by research_id, so Stop cancels deterministically even when the
# disconnect never reaches us (e.g. behind a buffering proxy).
_ACTIVE_RUNS = {}


def _sse(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


class ToolEventCollector(BaseCallbackHandler):
    """Forwards tool start/end runs to the SSE queue.

    LangGraph propagates callbacks into sync nodes, where tools are invoked
    directly (search.invoke, scrape.invoke, ...), so no node changes needed.
    """

    def __init__(self, queue: asyncio.Queue):
        self.queue = queue

    @staticmethod
    def _label(inputs) -> str:
        if isinstance(inputs, dict):
            for value in inputs.values():
                if isinstance(value, str) and value:
                    return value[:80]
        if isinstance(inputs, str):
            return inputs[:80]
        return ""

    def on_tool_start(self, serialized, input_str, *, run_id, inputs=None, **kwargs):
        name = (
            serialized.get("name", "tool")
            if isinstance(serialized, dict)
            else "tool"
        )
        # String-invoked tools deliver their argument via input_str;
        # dict-invoked ones via inputs.
        detail = self._label(inputs) or (
            input_str[:80] if isinstance(input_str, str) else ""
        )
        self.queue.put_nowait(
            _sse(
                "tool_start",
                {"run_id": str(run_id), "name": name, "input": detail},
            )
        )

    def on_tool_end(self, output, *, run_id, **kwargs):
        self.queue.put_nowait(_sse("tool_end", {"run_id": str(run_id)}))


def _chunk_parts(chunk) -> list:
    """Split an ``AIMessageChunk`` into ("reasoning"|"text", str) parts.

    Providers encode reasoning differently: v1 ``content_blocks``, Gemini
    thought parts, plain string deltas, and ``reasoning_content`` in
    additional_kwargs on some OpenAI-compatible gateways.
    """
    parts = []

    def add(kind, text):
        if text:
            parts.append((kind, text))

    kwargs = getattr(chunk, "additional_kwargs", None) or {}
    add("reasoning", kwargs.get("reasoning_content"))

    blocks = getattr(chunk, "content_blocks", None)
    if blocks:
        for block in blocks:
            block_type = block.get("type")
            if block_type in _THOUGHT_TYPES:
                add(
                    "reasoning",
                    block.get("reasoning") or block.get("thinking"),
                )
            elif block_type == "text":
                add("text", block.get("text"))
        return parts

    content = chunk.content
    if isinstance(content, str):
        if kwargs.get("thought"):
            add("reasoning", content)
        else:
            add("text", content)
    elif isinstance(content, list):
        for part in content:
            if isinstance(part, dict):
                if part.get("type") in _THOUGHT_TYPES or part.get("thought"):
                    add(
                        "reasoning",
                        part.get("thinking")
                        or part.get("reasoning")
                        or part.get("text"),
                    )
                else:
                    add("text", part.get("text"))
            elif isinstance(part, str):
                add("text", part)
    return parts


@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [
            {"id": _MODEL_IDS[backend], "object": "model", "owned_by": backend}
            for backend in configured_llm_backends()
        ],
    }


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
        queue: asyncio.Queue = asyncio.Queue()
        final_state = {}

        async def produce():
            try:
                queue.put_nowait(_sse("start", {"research_id": research_id}))
                agent = create_agent()
                collector = ToolEventCollector(queue)

                research_config = get_research_config("normal", 5, 0.1)
                initial_state = {
                    "topic": research_request.topic,
                    **research_config,
                }

                num_articles_seen = 0
                num_papers_seen = 0

                async for mode, event in agent.astream(
                    initial_state,
                    config={
                        "recursion_limit": get_recursion_limit(),
                        "callbacks": [collector],
                    },
                    stream_mode=["updates", "values", "messages"],
                ):
                    if mode == "values":
                        final_state.update(event)
                        continue

                    if mode == "messages":
                        chunk, metadata = event
                        node = metadata.get("langgraph_node")
                        # Reasoning streams from every LLM call; answer text
                        # only from the report draft.
                        lines = []
                        for kind, text in _chunk_parts(chunk):
                            if kind == "reasoning":
                                lines.append(_sse("reasoning", {"text": text}))
                            elif node == _STREAM_NODE:
                                lines.append(_sse("token", {"text": text}))
                        if lines:
                            queue.put_nowait("".join(lines))
                        continue

                    for node_name, output in event.items():
                        articles = output.get("articles", {}) if output else {}
                        if articles and isinstance(articles, dict):
                            new_articles = []
                            for url, data in articles.items():
                                title = ""
                                if isinstance(data, dict):
                                    title = (
                                        data.get("title", "")
                                        or data.get("content", "")[:80]
                                    )
                                new_articles.append(
                                    {
                                        "url": url,
                                        "title": title[:120],
                                        "source": url.split("/")[2]
                                        if "//" in url
                                        else url,
                                    }
                                )
                            if new_articles and len(new_articles) > num_articles_seen:
                                batch = new_articles[num_articles_seen:]
                                num_articles_seen = len(new_articles)
                                queue.put_nowait(
                                    _sse("articles", batch)
                                )

                        papers = output.get("academic_papers", []) or []
                        if papers and len(papers) > num_papers_seen:
                            batch = papers[num_papers_seen:]
                            num_papers_seen = len(papers)
                            for p in batch:
                                queue.put_nowait(
                                    _sse(
                                        "paper",
                                        {
                                            "id": p.get("id", ""),
                                            "title": p.get("title", "")[:120],
                                            "authors": p.get("authors", [])[:3],
                                            "source": p.get(
                                                "source", "arxiv"
                                            ),
                                            "year": str(p.get("published", ""))[
                                                :4
                                            ]
                                            if p.get("published")
                                            else "",
                                            "url": p.get("pdf_url") or "",
                                            "summary": p.get("summary", ""),
                                        },
                                    )
                                )

                        analyses = output.get("paper_analyses", {}) or {}
                        if analyses and isinstance(analyses, dict):
                            for pid, analysis in analyses.items():
                                queue.put_nowait(
                                    _sse(
                                        "pdf_extracted",
                                        {
                                            "id": pid,
                                            "title": analysis.get("title", "")[
                                                :120
                                            ],
                                            "authors": analysis.get(
                                                "authors", []
                                            )[:3],
                                            "methodology": analysis.get(
                                                "methodology", ""
                                            ),
                                            "pages": analysis.get("pages", 0),
                                            "chunks": analysis.get(
                                                "chunks_count", 0
                                            ),
                                            "url": analysis.get("url") or "",
                                        },
                                    )
                                )

                # A missing report means the graph failed. Re-running the
                # graph here would duplicate searches and side effects.
                if not final_state.get("report"):
                    raise RuntimeError("Research graph ended without a report")

                # Fields must come from the full final state; nodes like
                # verify_citations return narrow deltas.
                research_data = {
                    "topic": research_request.topic,
                    "report": final_state["report"],
                    "timestamp": datetime.now().isoformat(),
                    "research_history": final_state.get("research_history", []),
                    "source_credibility": final_state.get(
                        "source_credibility", {}
                    ),
                    "research_depth": final_state.get(
                        "research_depth", "normal"
                    ),
                }
                add_history_entry(research_id, research_data)

                queue.put_nowait(
                    _sse(
                        "report",
                        {
                            "report": research_data["report"],
                            "research_id": research_id,
                        },
                    )
                )
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.exception(
                    "Error processing research for topic %s",
                    research_request.topic,
                )
                queue.put_nowait(_sse("error", {"error": str(e)}))
            finally:
                queue.put_nowait(None)

        producer = asyncio.create_task(produce())
        _ACTIVE_RUNS[research_id] = producer

        try:
            while True:
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=15)
                except asyncio.TimeoutError:
                    # A producer killed before it ever ran never enqueues
                    # the None sentinel.
                    if producer.done():
                        break
                    yield "event: heartbeat\ndata: {}\n\n"
                    continue
                if item is None:
                    break
                yield item
            try:
                await producer
            except asyncio.CancelledError:
                pass
        except asyncio.CancelledError:
            # Cancelling the producer closes the astream iterator, so no new
            # supersteps launch. Ceiling: a sync LLM call already running in
            # a worker thread finishes server-side, result discarded.
            producer.cancel()
            try:
                await producer
            except BaseException:
                pass
            raise
        finally:
            _ACTIVE_RUNS.pop(research_id, None)

    return StreamingResponse(research_stream(), media_type="text/event-stream")


@app.post("/research/{research_id}/stop")
async def stop_research(research_id: str):
    """Cancel an in-flight research run; no-op for unknown/finished IDs."""
    if not re.match(
        r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", research_id
    ):
        raise HTTPException(status_code=400, detail="Invalid research ID format")

    task = _ACTIVE_RUNS.get(research_id)
    if task is None:
        raise HTTPException(
            status_code=404, detail="No active research run for this ID"
        )
    # Pop before cancelling so a duplicate Stop gets a clean 404.
    _ACTIVE_RUNS.pop(research_id, None)
    task.cancel()
    return {"stopped": True}


@app.get("/research/{research_id}")
async def get_research(research_id: str):
    """Get a previous research result by ID."""
    if not re.match(
        r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", research_id
    ):
        raise HTTPException(status_code=400, detail="Invalid research ID format")

    research_data = get_history(research_id)
    if research_data is None:
        raise HTTPException(status_code=404, detail="Research not found")
    return research_data


@app.get("/preview")
@limiter.limit("30/minute")
def preview(request: Request, url: str):
    """Frame-friendly proxy so the reader pane shows the live page, not
    extracted text: frame-blocking headers are dropped (we re-serve the HTML)
    and a <base> tag keeps relative resources pointing at the source."""
    if not url.startswith(("http://", "https://")):
        raise HTTPException(status_code=400, detail="Unsupported URL scheme")

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
    }
    try:
        resp = requests.get(
            url,
            timeout=config.SCRAPE_TIMEOUT,
            headers=headers,
            allow_redirects=True,
        )
        resp.raise_for_status()
    except requests.RequestException as e:
        logger.warning(f"Preview fetch failed for {url}: {e}")
        raise HTTPException(status_code=502, detail="Could not fetch this URL")

    # Redirects can leave the allowlist; re-check the final destination.
    if not is_safe_url(str(resp.url)):
        raise HTTPException(status_code=403, detail="Redirected to an unsafe URL")

    content_type = resp.headers.get("content-type", "")
    if "text/html" not in content_type and not content_type.startswith("application/xhtml"):
        return Response(
            content=(
                "<!DOCTYPE html><html><body style='font-family:sans-serif;"
                "padding:24px'>This source is not an HTML page. Use "
                "&#8220;Open original&#8221; to view it.</body></html>"
            ),
            media_type="text/html",
        )

    base_tag = f'<base href="{escape(str(resp.url), quote=True)}">'
    page = resp.text
    head_match = re.search(r"<head[^>]*>", page, re.IGNORECASE)
    if head_match:
        page = page[: head_match.end()] + base_tag + page[head_match.end() :]
    else:
        page = base_tag + page

    return Response(content=page, media_type="text/html")


@app.get("/source-content")
@limiter.limit("30/minute")
def source_content(request: Request, url: str):
    """Readable text for the sidebar reader pane; reuses the scrape tooling."""
    if not (url.startswith("http://") or url.startswith("https://")):
        raise HTTPException(status_code=400, detail="Unsupported URL scheme")

    result = scrape.invoke({"url": url})
    content = (result or {}).get("content", "")
    if not content:
        raise HTTPException(
            status_code=502, detail="Could not extract readable content from this URL"
        )

    return {"title": (result or {}).get("title", ""), "content": content[:50000]}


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
    if not re.match(
        r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", research_id
    ):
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

        # class on <code> carries the figure language client renderers key on
        allowed_attributes = {
            "a": ["href", "title", "id"],
            "code": ["class"],
            "div": ["id", "class"],
            "img": ["src", "alt", "title", "width", "height"],
            "th": ["align"],
            "td": ["align"],
        }

        # fenced_code keeps mermaid figures as ``` blocks
        raw_html = markdown.markdown(
            research_data["report"], extensions=["fenced_code"]
        )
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
