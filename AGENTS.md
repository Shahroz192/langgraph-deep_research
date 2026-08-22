# LangGraph Deep Research Agent - Development Guidelines

## Build & Test Commands

**Package Management:** Use `uv` for Python development

- Install dependencies: `uv pip install -r requirements.txt`
- Run application: `deep-research "topic"` or `deep-research-server`
- Run tests: `python -m pytest` (single test: `python -m pytest tests/test_file.py::test_function`)

## Code Style Guidelines

**Imports:**

- Standard library imports first, then third-party, then local imports
- Use absolute imports for local modules: `from langgraph_deep_research.config import config`
- Group imports by type with blank lines between groups

**Formatting & Types:**

- Use type hints consistently: `def function(param: str) -> List[str]:`
- Follow PEP 8 for line length (88-100 chars acceptable)
- Use f-strings for string formatting
- Class names: PascalCase, functions/variables: snake_case

**Error Handling:**

- Use structured logging with `structlog` or standard `logging`
- Implement retry logic with exponential backoff for external APIs
- Use try/except blocks for network operations and file I/O
- Validate environment variables on startup

**Project Structure:**

- Main entry points: `src/langgraph_deep_research/main.py`, `src/langgraph_deep_research/api.py`
- Configuration: Centralized in `src/langgraph_deep_research/config.py`
- Query generation: Planner decomposes topics in `src/langgraph_deep_research/graph.py` (`plan_research`)
- Tools: Reusable tools in `src/langgraph_deep_research/tools.py`

**Testing:**

- Use pytest with fixtures in `tests/conftest.py`
- Mock external dependencies (APIs, network calls)
- Test both happy path and error scenarios
