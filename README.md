# LangGraph Deep Research Agent

An AI-powered research assistant that automates the process of researching topics using LangGraph, Gemini, and DuckDuckGo.

## Features

- Automatically generates search queries for any topic
- Searches the web using DuckDuckGo
- Scrapes relevant articles and web pages
- Analyzes findings with Gemini AI
- Generates comprehensive Markdown reports
- Modern web UI with real-time progress tracking
- Export reports as PDF or Markdown files

## Installation

1. Install dependencies:
   ```bash
   uv pip install -r requirements.txt
   ```

2. Set up your environment:
   Create a `.env` file in the root of the project and add your Gemini API key:
   ```
   GEMINI_API_KEY=your_api_key_here
   ```

## Usage

### Command Line
```bash
deep-research "your research topic"
```

### Web UI
```bash
uvicorn src.langgraph_deep_research.api:app --reload
```
Then open http://localhost:8000 in your browser.

## How It Works

1. **Query Generation**: Creates 5-10 targeted search queries based on your topic
2. **Web Search**: Uses DuckDuckGo to find relevant articles for each query
3. **Content Scraping**: Extracts text content from the discovered web pages
4. **Analysis**: Uses Gemini AI to analyze the scraped content and identify key findings
5. **Report Generation**: Compiles a comprehensive Markdown report with structured sections