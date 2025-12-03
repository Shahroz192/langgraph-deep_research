# LangGraph Deep Research Agent

![Build Status](https://img.shields.io/badge/build-passing-brightgreen)
![Version](https://img.shields.io/badge/version-0.1.0-blue)
![License](https://img.shields.io/badge/license-MIT-green)

## Description

An AI-powered research assistant that automates the process of researching topics using LangGraph, Cerebras (Qwen), and DuckDuckGo.

This tool automatically generates search queries, searches the web, scrapes content, analyzes findings with Cerebras AI, and generates comprehensive Markdown reports. It features specialized agents for Technical, Business, and Academic research, and dynamically adjusts its research depth based on the topic's complexity. It can be used via command-line or through a web interface with real-time progress tracking.

## Key Features

- **Automated Research:** Automatically generates targeted search queries for any topic.
- **Specialized Agents:** Utilizes Technical, Business, and Academic agents for domain-specific research.
- **Dynamic Research Depth:** Automatically determines the research depth (shallow, normal, or deep) based on the topic's complexity.
- **Web Scraping and Analysis:** Searches the web using DuckDuckGo, scrapes relevant articles, and analyzes findings with Cerebras AI.
- **Comprehensive Reports:** Generates detailed Markdown reports with structured sections.
- **Web UI:** Modern web interface with real-time progress tracking.
- **Exportable Reports:** Export reports as Markdown or HTML files.

## Tech Stack

- **Language:** Python 3.11+
- **Frameworks & Libraries:**
  - LangChain & LangGraph for agent orchestration
  - FastAPI for the web API
  - Cerebras (Qwen) for AI-powered analysis
  - BeautifulSoup4 for web scraping
  - DuckDuckGo Search for web searches
  - Sentence Transformers & Scikit-learn for content filtering
- **Frontend:** HTML, CSS, JavaScript
- **Package Management:** uv

## Architecture Diagram

```mermaid
graph TD
    %% Nodes
    START((Start))
    END((End))
    
    subgraph "Planning Phase"
        assess_topic_complexity[Assess Topic Complexity]
        generate_queries[Generate Search Queries]
    end

    subgraph "Research Loop"
        search_information[Search Information]
        scrape_articles[Scrape Articles]
        categorize_sources[Categorize Sources]
        filter_and_score[Filter & Score Content]
        summarize_articles[Summarize Articles]
        extract_key_insights[Extract Key Insights]
        analyze_findings[Analyze Findings]
        refine_queries[Refine Queries]
    end

    subgraph "Verification & Reporting"
        verify_facts[Verify Facts]
        generate_report[Generate Report]
    end

    %% Edges
    START --> assess_topic_complexity
    assess_topic_complexity --> generate_queries
    generate_queries --> search_information
    
    search_information --> scrape_articles
    scrape_articles --> categorize_sources
    categorize_sources --> filter_and_score
    filter_and_score --> summarize_articles
    summarize_articles --> extract_key_insights
    extract_key_insights --> analyze_findings

    %% Conditional Logic
    analyze_findings -- "Need more info" --> refine_queries
    analyze_findings -- "Sufficient info" --> verify_facts

    %% Loop back
    refine_queries --> search_information

    %% Final Steps
    verify_facts --> generate_report
    generate_report --> END
```

## Installation and Setup

### Prerequisites

- Python 3.11 or higher
- Cerebras API key

### Clone

```bash
git clone https://github.com/shahroz192/langgraph-deep-research.git
cd langgraph-deep-research
```

### Install Dependencies

```bash
uv pip install -r requirements.txt
```

### Configure Environment

Create a `.env` file in the root of the project and add your Cerebras API key:

```env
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

Then open <http://localhost:8000> in your browser.

## Running Tests

```bash
pytest
```

## Contributing

Contributions are welcome! Please fork the repo, create a branch, and submit a PR.

## License

This project is licensed under the MIT License.
