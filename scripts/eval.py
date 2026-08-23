#!/usr/bin/env python3
"""Run evaluation benchmark on research quality.

Usage:
    python scripts/eval.py                          # run all topics
    python scripts/eval.py --topics 2               # run first 2 topics
    python scripts/eval.py --output results.json    # save to file
"""

import json
import time
import argparse
import logging
from pathlib import Path

from langgraph_deep_research.graph import create_agent, get_research_config

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

TOPICS = [
    "Attention mechanisms in transformers",
    "RLHF alignment methods",
    "Mixture of experts models",
    "Diffusion models for image generation",
    "Graph neural networks for drug discovery",
]


def run_eval(topics, output_path=None):
    results = []
    agent = create_agent()

    for topic in topics:
        logger.info(f"Evaluating: {topic}")
        start = time.time()

        try:
            result = agent.invoke(
                {
                    "topic": topic,
                    **get_research_config("normal", 5, 0.1),
                }
            )
            elapsed = time.time() - start
        except Exception as e:
            logger.error(f"Failed to evaluate '{topic}': {e}")
            results.append(
                {
                    "topic": topic,
                    "status": "error",
                    "error": str(e),
                }
            )
            continue

        verification = result.get("citation_verification", {})
        papers = result.get("paper_ids", [])
        report = result.get("report", "")

        entry = {
            "topic": topic,
            "status": "success",
            "elapsed_seconds": round(elapsed, 1),
            "papers_found": len(papers),
            "claims_verified": verification.get("verified_claims", 0),
            "total_claims": verification.get("total_claims", 0),
            "accuracy": round(verification.get("claim_accuracy", 0) * 100, 1),
            "report_length": len(report),
            "report_preview": report[:500] + "..." if len(report) > 500 else report,
        }
        results.append(entry)
        logger.info(
            f"  Done: {entry['accuracy']}% accuracy, {entry['papers_found']} papers"
        )

    avg_accuracy = sum(
        r.get("accuracy", 0) for r in results if r.get("status") == "success"
    )
    avg_papers = sum(
        r.get("papers_found", 0) for r in results if r.get("status") == "success"
    )
    count = sum(1 for r in results if r.get("status") == "success")

    summary = {
        "total_topics": len(topics),
        "successful": count,
        "failed": len(topics) - count,
        "average_accuracy": round(avg_accuracy / count, 1) if count > 0 else 0,
        "average_papers": round(avg_papers / count, 1) if count > 0 else 0,
        "results": results,
    }

    print("\n=== Evaluation Results ===\n")
    print(json.dumps(summary, indent=2))

    if output_path:
        Path(output_path).write_text(json.dumps(summary, indent=2))
        print(f"\nResults saved to {output_path}")

    return summary


def main():
    parser = argparse.ArgumentParser(description="Run research quality evaluation")
    parser.add_argument(
        "--topics", type=int, default=None, help="Number of topics to evaluate"
    )
    parser.add_argument("--output", type=str, default=None, help="Output file path")
    args = parser.parse_args()

    topics = TOPICS[: args.topics] if args.topics else TOPICS
    run_eval(topics, args.output)


if __name__ == "__main__":
    main()
