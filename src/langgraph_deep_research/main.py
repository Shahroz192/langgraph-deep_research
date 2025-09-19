import argparse
import logging
import os
from dotenv import load_dotenv
from langgraph_deep_research.graph import create_agent, set_research_options

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def main():
    load_dotenv()

    # Check if CEREBRAS_API_KEY is set
    if not os.getenv("CEREBRAS_API_KEY"):
        logger.error("CEREBRAS_API_KEY environment variable is not set.")
        logger.info(
            "Please set the CEREBRAS_API_KEY environment variable with your Cerebras API key."
        )
        return

    logger.info("Starting Deep Research Agent")
    parser = argparse.ArgumentParser(description="Deep Research Agent")
    parser.add_argument("topic", type=str, help="The topic to research")
    parser.add_argument(
        "--depth",
        type=str,
        choices=["quick", "normal", "comprehensive"],
        default="normal",
        help="Research depth (default: normal)",
    )
    parser.add_argument(
        "--parallelism",
        type=int,
        default=5,
        help="Maximum number of parallel requests (default: 5)",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=0.1,
        help="Minimum relevance score for articles (default: 0.1)",
    )
    args = parser.parse_args()
    logger.info(f"Research topic: {args.topic}")
    logger.info(f"Research depth: {args.depth}")
    logger.info(f"Parallelism: {args.parallelism}")
    logger.info(f"Minimum relevance score: {args.min_score}")
    set_research_options(args.depth, args.parallelism, args.min_score)
    agent = create_agent()
    initial_state = {
        "topic": args.topic,
    }
    logger.info("Starting research process")
    result = agent.invoke(initial_state, config={"recursion_limit": 100})
    print("\n--- FINAL REPORT ---")
    print(result["report"])
    logger.info("Research process completed")


if __name__ == "__main__":
    main()
