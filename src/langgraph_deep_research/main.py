import argparse
import logging
from dotenv import load_dotenv
from langgraph_deep_research.graph import create_agent, get_research_config
from langgraph_deep_research.config import config
from langgraph_deep_research.llm_config import configured_llm_backends

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def main():
    load_dotenv()

    if not configured_llm_backends():
        logger.error("No supported LLM backend is configured.")
        logger.info(
            "Please set KILO_API_KEY or GOOGLE_API_KEY before running research."
        )
        return

    logger.info("Starting Deep Research Agent")
    parser = argparse.ArgumentParser(description="Deep Research Agent")
    parser.add_argument("topic", type=str, help="The topic to research")
    parser.add_argument(
        "--parallelism",
        type=int,
        default=config.MAX_WORKERS,
        help=f"Maximum number of parallel requests (default: {config.MAX_WORKERS})",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=config.MIN_RELEVANCE_SCORE,
        help=f"Minimum relevance score for articles (default: {config.MIN_RELEVANCE_SCORE})",
    )
    args = parser.parse_args()
    logger.info(f"Research topic: {args.topic}")
    logger.info(f"Parallelism: {args.parallelism}")
    logger.info(f"Minimum relevance score: {args.min_score}")

    research_config = get_research_config("normal", args.parallelism, args.min_score)

    agent = create_agent()
    initial_state = {
        "topic": args.topic,
        **research_config,
    }
    logger.info("Starting research process")
    result = agent.invoke(
        initial_state, config={"recursion_limit": config.MAX_RECURSION_LIMIT}
    )
    print("\n--- FINAL REPORT ---")
    print(result["report"])
    logger.info("Research process completed")


if __name__ == "__main__":
    main()
