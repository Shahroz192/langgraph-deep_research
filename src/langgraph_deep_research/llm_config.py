"""Configuration for the LLM used in the research agents."""

from langchain_cerebras import ChatCerebras
from .config import config

# Initialize the LLM
llm = ChatCerebras(model=config.LLM_MODEL, api_key=config.CEREBRAS_API_KEY)
