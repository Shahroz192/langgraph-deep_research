import argparse
import logging
from dotenv import load_dotenv
from .graph import create_agent

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def main():
    load_dotenv()
    logger.info("Starting Deep Research Agent")

    parser = argparse.ArgumentParser(description="Deep Research Agent")
    parser.add_argument("topic", type=str, help="The topic to research")
    args = parser.parse_args()

    logger.info(f"Research topic: {args.topic}")

    agent = create_agent()

    initial_state = {
        "topic": args.topic,
        "queries": [],
        "articles": {},
        "findings": [],
        "report": "",
        "messages": [],
    }

    logger.info("Starting research process")
    result = agent.invoke(initial_state)

    print("\n--- FINAL REPORT ---")
    print(result["report"])

    logger.info("Research process completed")


if __name__ == "__main__":
    main()
