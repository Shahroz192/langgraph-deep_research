"""Configuration for the LLM used in the research agents."""

import os
from dotenv import load_dotenv
from langchain_cerebras import ChatCerebras

load_dotenv()
# Initialize the LLM
llm = ChatCerebras(
    model="qwen-3-235b-a22b-instruct-2507", api_key=os.getenv("CEREBRAS_API_KEY")
)
