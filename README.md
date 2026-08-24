# LangGraph Deep Research Agent

![Build Status](https://img.shields.io/badge/build-passing-brightgreen)
![Version](https://img.shields.io/badge/version-0.2.0-blue)
![License](https://img.shields.io/badge/license-MIT-green)

## Description

An AI-powered research assistant that automates bounded, source-backed research with LangGraph, Kilo or Gemini, DuckDuckGo, arXiv, and Semantic Scholar.

The agent first decomposes a topic into a research outline of subquestions, then runs bounded search rounds that target uncovered subquestions. Sources are keyword-filtered and reranked by an LLM relevance triage before scraping; analysis extracts atomic claims with source references instead of prose summaries. Reports are rendered from the claim store against the outline, pass through a critique-revision step, and gain textbook-style illustrations when the content warrants them. Report claims are checked against stored academic-paper chunks using deterministic keyword evidence; unsupported claims remain unverified instead of being silently accepted.

## Key Features

- **Planner-Driven Research:** One LLM call decomposes the topic into subquestions with per-subquestion search queries, picks the research depth, and decides whether academic sources apply.
- **Deterministic Coverage Loop:** Search rounds walk the outline — each refinement round queues the next batch of open subquestions' pre-planned queries. No LLM routing call; the loop ends when all subquestions are covered or the iteration budget is spent.
- **Structured Claims:** Analysis returns atomic claims with source URLs and outline attribution (with fuzzy URL matching), plus a deterministic per-source fallback when both analysis models fail. Reports render from this claim store.
- **Source Quality Controls:** Keyword prefiltering, one batched LLM relevance-triage call on top candidates, per-hostname diversity caps in source selection, and reserved analysis slots for newest-round sources so refinement finds actually reach the report.
- **Critique Pass:** The draft is reviewed once against the outline for unaddressed subquestions, unsupported generalizations, and unacknowledged contradictions before finalization.
- **Academic Paper Retrieval:** Searches arXiv and Semantic Scholar, extracts PDFs, and chunks papers for verification.
- **Cited-Source Evidence:** Attaches supporting paper passages to claims that pass deterministic evidence matching; evidence blocks are deduplicated by paper chunk.
- **Auto-Generated Figures:** When content warrants it, the agent embeds textbook-style illustrations from the claims — Mermaid timelines/flowcharts, Chart.js charts, SMILES molecular structures, and LaTeX equations — rendered inline in the web UI, HTML exports, and anywhere Markdown is viewed. Opinion/advice topics correctly get no figures.
- **Bounded Work:** Limits academic queries, papers, analyzed web sources, iterations, and figure count to keep runs predictable.
- **No Semantic Embeddings:** Citation matching uses stored text chunks and deterministic keyword overlap.
- **Honest Reporting:** Unanswered subquestions are stated explicitly rather than papered over; conflicting sources are noted as conflicts.
- **Streaming Chat UI:** Chat-style interface where report text streams token by token, model thinking traces appear in a collapsible reasoning panel, each tool call gets a live status row, and a Stop button cancels the in-flight run server-side.
- **Exportable Reports:** Export reports as Markdown or standalone HTML files.

## Tech Stack

- **Language:** Python 3.11+
- **Frameworks & Libraries:**
  - LangChain & LangGraph for pipeline orchestration
  - FastAPI for the web API
  - Kilo and/or Gemini for AI-powered planning, triage, claim extraction, reports, and figures
  - BeautifulSoup4 for web scraping
  - DuckDuckGo Search for web searches
  - Deterministic keyword scoring for content filtering and citation evidence
- **Frontend:** HTML, CSS, JavaScript with marked, DOMPurify, mermaid.js, Chart.js, SmilesDrawer, KaTeX
- **Package Management:** uv

## Architecture Diagram

```mermaid
graph TD
    %% Nodes
    START((Start))
    END((End))

    subgraph "Planning"
        plan_research[Plan Research<br>outline + depth + source mix]
    end

    subgraph "Research Loop"
        refine_queries[Refine Queries<br>next open subquestions]
        search_information[Search Web]
        search_academic[Search Academic Sources]
        scrape_articles[Scrape Articles]
        categorize_sources[Categorize Sources]
        filter_and_score[Filter, Triage & Score]
        extract_papers[Extract Papers]
        analyze_findings[Extract Claims & Mark Coverage]
    end

    subgraph "Verification & Reporting"
        generate_literature_review[Generate Literature Review]
        generate_report_draft[Generate Report Draft<br>from claims + outline]
        critique_report[Critique & Revise]
        generate_figures[Generate Figures<br>mermaid / charts / molecules / equations]
        verify_citations[Verify Citations]
    end

    %% Edges
    START --> plan_research
    plan_research --> search_information
    plan_research --> search_academic

    refine_queries --> search_information
    search_information --> scrape_articles
    search_academic --> scrape_articles
    scrape_articles --> categorize_sources
    categorize_sources --> filter_and_score
    filter_and_score --> extract_papers
    extract_papers --> analyze_findings

    %% Deterministic conditional logic
    analyze_findings -- "Open subquestions remain" --> refine_queries
    analyze_findings -- "Coverage complete / budget spent" --> generate_literature_review

    %% Final Steps
    generate_literature_review --> generate_report_draft
    generate_report_draft --> critique_report
    critique_report --> generate_figures
    generate_figures --> verify_citations
    verify_citations --> END
```

The research loop is fully deterministic: `plan_research` assigns every subquestion a search query up front, `refine_queries` just walks the outline, and routing needs no LLM call. The report renders once from structured claims, gets one critique revision, gains figures when warranted, and citation verification attaches evidence without a second report-generation pass.

## Installation and Setup

### Prerequisites

- Python 3.11 or higher
- At least one supported LLM key: `KILO_API_KEY` or `GOOGLE_API_KEY` (both are recommended for fallback)
- Optional: arXiv and Semantic Scholar access; Semantic Scholar API-key configuration is supported but not required

### Clone

```bash
git clone https://github.com/shahroz192/langgraph-deep-research.git
cd langgraph-deep-research
```

### Install Dependencies

```bash
uv sync
```

### Configure Environment

Create a `.env` file in the root of the project and add your API keys:

```env
KILO_API_KEY=your_kilo_key_here
GOOGLE_API_KEY=your_google_ai_key_here
PRIMARY_LLM=kilo  # or gemini
```

`PRIMARY_LLM` selects the first provider. The other configured provider is used as a temporary fallback when the primary provider is rate-limited or unavailable. `GEMINI_API_KEY` is also accepted as an alias for `GOOGLE_API_KEY`.

Optional: `KILO_REASONING_EFFORT` forwards a reasoning-effort setting to reasoning-capable Kilo models so their thinking traces stream into the UI.

## Usage

### Command Line

```bash
uv run deep-research "your research topic"
```

### Web UI

```bash
uv run deep-research-server
```

Then open <http://localhost:8000> in your browser.

### HTTP API

The server also exposes a JSON/SSE API:

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/research` | Start a run; returns an SSE stream with progress, token (`token`), and reasoning (`reasoning`) events |
| `POST` | `/research/{id}/stop` | Cancel an in-flight run |
| `GET` | `/research/{id}` | Fetch a previous result by ID |
| `GET` | `/research-history` | List past research runs |
| `GET` | `/source-content?url=...` | Readable text for a source URL (citation previews) |
| `GET` | `/preview` and `/export/{id}` | Preview / export a report (Markdown or HTML) |
| `GET` | `/v1/models` | OpenAI-compatible model discovery for the configured backends |
| `GET` | `/health` | Health check |

Rate limits: 5 research starts/minute, 30 source-content reads/minute.

## Running Tests

Unit tests run by default and never touch the network:

```bash
pytest
```

End-to-end evaluation tests run real searches and LLM calls (minutes per test) and are opt-in:

```bash
pytest -m eval
```
