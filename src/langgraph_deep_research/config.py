"""Configuration settings for the LangGraph Deep Research application."""

import os
from typing import List
from dotenv import load_dotenv

load_dotenv()


class Config:
    """Application configuration."""

    # LLM Settings
    CEREBRAS_API_KEY = os.getenv("CEREBRAS_API_KEY")
    LLM_MODEL = "qwen-3-235b-a22b-instruct-2507"

    # Research Settings
    DEFAULT_RESEARCH_DEPTH = "normal"
    MAX_WORKERS = 5
    MIN_RELEVANCE_SCORE = 0.1
    MAX_ITERATIONS = 5
    SEARCH_TIMEOUT = 10
    SCRAPE_TIMEOUT = 15
    MAX_RETRIES = 3
    BACKOFF_FACTOR = 2
    FAILURE_THRESHOLD = 5
    TIMEOUT = 60

    # Credibility Settings
    CREDIBLE_DOMAINS: List[str] = [
        "edu",
        "gov",
        "org",
        "mil",
        "nature.com",
        "science.org",
        "ieee.org",
        "acm.org",
        "springer.com",
        "wiley.com",
        "elsevier.com",
        "nih.gov",
        "arxiv.org",
        "researchgate.net",
        "scholar.google.com",
        "reuters.com",
        "apnews.com",
        "bbc.com",
        "npr.org",
        "pbs.org",
        "economist.com",
        "bloomberg.com",
        "wsj.com",
        "nytimes.com",
        "washingtonpost.com",
        "ft.com",
    ]

    LESS_CREDIBLE_DOMAINS: List[str] = [
        "blogspot.com",
        "wordpress.com",
        "medium.com",
        "buzzfeed.com",
        "dailymail.co.uk",
        "nypost.com",
        "rt.com",
        "sputniknews.com",
        "breitbart.com",
        "infowars.com",
        "naturalnews.com",
    ]


config = Config()
