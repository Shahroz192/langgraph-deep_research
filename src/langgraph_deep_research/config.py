"""Configuration settings for the LangGraph Deep Research application."""

import os
from typing import List, Optional
from dotenv import load_dotenv

load_dotenv()


class Config:
    """Application configuration."""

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
    # No bare open TLDs ("org", "com", "net") here: endswith matching would grant
    # 0.9 to every site on them. Restricted registries (.edu, .gov, .mil) are fine.
    CREDIBLE_DOMAINS: List[str] = [
        "edu",
        "gov",
        "mil",
        "ac.uk",
        "nature.com",
        "science.org",
        "ieee.org",
        "acm.org",
        "springer.com",
        "wiley.com",
        "elsevier.com",
        "nih.gov",
        "arxiv.org",
        "aclanthology.org",
        "openreview.net",
        "proceedings.mlr.press",
        "neurips.cc",
        "jmlr.org",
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

    # Academic Sources
    SEMANTIC_SCHOLAR_API_KEY: Optional[str] = os.getenv("SEMANTIC_SCHOLAR_API_KEY")
    ARXIV_MAX_RESULTS: int = 25
    SEMANTIC_SCHOLAR_LIMIT: int = 20

    # PDF Processing
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200
    MAX_PDF_SIZE_MB: int = 50
    PDF_DOWNLOAD_TIMEOUT: int = 120

    # Google Gemini (analysis + report generation via gemini_llm)
    GOOGLE_API_KEY: Optional[str] = os.getenv("GOOGLE_API_KEY") or os.getenv(
        "GEMINI_API_KEY"
    )

    # kilo.ai fallback (OpenAI-compatible gateway; used when a Gemini call fails)
    KILO_API_KEY: Optional[str] = os.getenv("KILO_API_KEY")
    KILO_BASE_URL: str = os.getenv("KILO_BASE_URL", "https://api.kilo.ai/api/gateway")
    KILO_MODEL: str = os.getenv("KILO_MODEL", "tencent/hy3:free")

    # LangGraph recursion limit
    MAX_RECURSION_LIMIT: int = int(os.getenv("MAX_RECURSION_LIMIT", "100"))


config = Config()
