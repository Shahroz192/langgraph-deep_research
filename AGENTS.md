# Project Overview

This project is a command-line deep research agent built with Python, LangGraph, and Gemini. It automates the process of researching a given topic by:

1. **Generating search queries:** Creates a list of relevant search queries based on the initial topic.
2. **Searching the web:** Uses DuckDuckGo to find articles and sources.
3. **Scraping content:** Extracts the text from the discovered web pages.
4. **Analyzing findings:** Uses a large language model to analyze the collected information and identify key insights.
5. **Generating a report:** Compiles the findings into a comprehensive Markdown report.

## Key Technologies

* **Python:** The core programming language.
* **LangGraph:** A library for building stateful, multi-actor applications with LLMs.
* **Gemini:** The large language model used for analysis and generation.
* **DuckDuckGo Search:** For web search functionality.
* **BeautifulSoup:** For web scraping.
* **FastAPI:** Included in the dependencies, but not actively used in the current version.

## Project Structure

* `src/langgraph_deep_research/main.py`: The main entry point for the command-line application.
* `src/langgraph_deep_research/graph.py`: Defines the LangGraph agent and the research workflow.
* `src/langgraph_deep_research/tools.py`: Implements the web search and scraping tools.
* `pyproject.toml`: The project's configuration file, including dependencies.

## Building and Running

1. **Install dependencies:**

    ```bash
    uv pip install -r requirements.txt
    ```

2. **Set up your environment:**

    Create a `.env` file in the root of the project and add your Gemini API key:

    ```
    GEMINI_API_KEY=your_api_key
    ```

3. **Run the agent:**

    You can run the agent from the command line using the `deep-research` script defined in `pyproject.toml`:

    ```bash
    deep-research "your research topic"
    ```

    For example:

    ```bash
    deep-research "The future of artificial intelligence"
    ```

## Development Conventions

* **Logging:** The project uses the `logging` module to provide detailed information about the research process.
* **Tools:** Custom tools are defined in `src/langgraph_deep_research/tools.py` using the `@tool` decorator from `langchain_core.tools`.
* **State Management:** The research process is managed as a state machine using LangGraph's `StateGraph`. The state is defined in the `ResearchState` class in `src/langgraph_deep_research/graph.py`.
