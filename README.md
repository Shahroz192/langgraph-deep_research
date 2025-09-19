# LangGraph Deep Research Agent

[![Build Status](...)](...)
[![Version](...)](...)
[![License](...)](...)

## Description

An AI-powered research assistant that automates the process of researching topics using LangGraph, Cerebras (Qwen), and DuckDuckGo.

This tool automatically generates search queries, searches the web, scrapes content, analyzes findings with Cerebras AI, and generates comprehensive Markdown reports. It can be used via command-line or through a web interface with real-time progress tracking.

## Key Features

- Automatically generates targeted search queries for any topic
- Searches the web using DuckDuckGo
- Scrapes relevant articles and web pages
- Analyzes findings with Cerebras AI
- Generates comprehensive Markdown reports with structured sections
- Modern web UI with real-time progress tracking
- Export reports as PDF or Markdown files
- Specialized agents for technical, business, and academic research

## Tech Stack

- **Language:** Python 3.11+
- **Frameworks & Libraries:**
  - LangChain & LangGraph for agent orchestration
  - FastAPI for the web API
  - Cerebras (Qwen) for AI-powered analysis
  - BeautifulSoup4 for web scraping
  - DDGS for DuckDuckGo search
  - Sentence Transformers & Scikit-learn for content filtering
- **Frontend:** HTML, CSS, JavaScript
- **Package Management:** uv

## Installation and Setup

### Prerequisites

- Python 3.11 or higher
- Cerebras API key

### Clone

```bash
git clone <repository-url>
cd langgraph-deep-research
```

### Install Dependencies

```bash
uv pip install -r requirements.txt
```

### Configure Environment

Create a `.env` file in the root of the project and add your Cerebras API key:

```
CEREBRAS_API_KEY=your_api_key_here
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

## Running Tests

```bash
pytest
```

## Contributing

Contributions are welcome! Please fork the repo, create a branch, and submit a PR.

## License

This project is licensed under the MIT License.