from ddgs import DDGS
from bs4 import BeautifulSoup
import requests
from langchain_core.tools import tool
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@tool("web_search")
def search(query: str):
    """
    Search the web using DuckDuckGo to find relevant information.

    Args:
        query (str): The search query string

    Returns:
        list: A list of dictionaries containing URLs and content snippets
    """
    try:
        logger.info(f"Searching for: {query}")
        ddgs = DDGS()
        results = list(ddgs.text(query, max_results=10))
        formatted_results = [
            {"url": res.get("href", ""), "content": res.get("body", "")}
            for res in results
        ]
        logger.info(f"Found {len(formatted_results)} results")
        return formatted_results
    except Exception as e:
        logger.error(f"Error during search: {e}")
        return []


@tool("web_scrape")
def scrape(url: str):
    """
    Scrape the content of a web page to extract text.

    Args:
        url (str): The URL to scrape

    Returns:
        str: The extracted text content or None if scraping fails
    """
    try:
        logger.info(f"Scraping URL: {url}")

        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
        }

        response = requests.get(url, timeout=10, headers=headers)
        response.raise_for_status()

        soup = BeautifulSoup(response.content, "html.parser")
        for script_or_style in soup(["script", "style"]):
            script_or_style.decompose()

        text = soup.get_text()
        # code to remove extra new lines
        lines = (line.strip() for line in text.splitlines())
        # code to remove extra spaces
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        cleaned_text = "\n".join(chunk for chunk in chunks if chunk)

        logger.info(f"Successfully scraped {len(cleaned_text)} characters from {url}")
        return cleaned_text
    except requests.RequestException as e:
        logger.error(f"Error scraping {url}: {e}")
        return None
    except Exception as e:
        logger.error(f"Unexpected error scraping {url}: {e}")
        return None
