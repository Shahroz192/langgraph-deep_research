import os
import logging
from datetime import datetime
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .graph import create_agent

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Deep Research API",
    description="A FastAPI-based API for automated deep research using LangGraph and Gemini.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:8000"],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization"],
)

static_files_path = os.path.join(os.path.dirname(__file__), "..", "..", "template")
app.mount("/static", StaticFiles(directory=static_files_path), name="static")


class ResearchRequest(BaseModel):
    topic: str = Field(..., description="The research topic to investigate")


@app.get("/")
async def root():
    html_path = os.path.join(static_files_path, "index.html")
    if not os.path.exists(html_path):
        raise HTTPException(status_code=404, detail="HTML file not found")
    return FileResponse(html_path)


@app.get("/health")
async def health_check():
    return {"status": "healthy", "timestamp": datetime.now()}


@app.post("/research")
async def research(request: ResearchRequest):
    try:
        logger.info(f"Starting research for topic: {request.topic}")
        agent = create_agent()
        initial_state = {
            "topic": request.topic,
        }
        result = agent.invoke(initial_state)
        logger.info(f"Research completed for topic: {request.topic}")
        return {"report": result["report"]}
    except Exception as e:
        logger.error(f"Error processing research for topic {request.topic}: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
