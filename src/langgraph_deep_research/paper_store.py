"""In-process store for papers and their text chunks.

Backed by module-level dicts instead of Postgres/pgvector: nothing needs
cross-process persistence — papers are re-fetched and re-chunked every run,
and the embeddings that motivated a vector DB were never read for retrieval.
"""

import logging
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

_papers: Dict[str, dict] = {}
_chunks: Dict[str, List[dict]] = {}


def upsert_paper(paper: dict) -> None:
    """Store or merge a paper by its id."""
    paper_id = paper.get("id")
    if not paper_id:
        return
    existing = _papers.get(paper_id, {})
    existing.update({k: v for k, v in paper.items() if v is not None})
    _papers[paper_id] = existing


def add_chunks(paper_id: str, chunks: List[dict]) -> None:
    """Append chunks for a paper, preserving their order."""
    _chunks.setdefault(paper_id, []).extend(chunks)


def get_paper(paper_id: str) -> Optional[dict]:
    """Return the stored paper, or None if never persisted."""
    paper = _papers.get(paper_id)
    if paper is not None:
        return paper
    return next(
        (
            candidate
            for candidate in _papers.values()
            if candidate.get("arxiv_id") == paper_id
        ),
        None,
    )


def get_chunks(paper_id: str) -> List[dict]:
    """Return the chunks stored for a paper, in insertion order."""
    return _chunks.get(paper_id, [])
