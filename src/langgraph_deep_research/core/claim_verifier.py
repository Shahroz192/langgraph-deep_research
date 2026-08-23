import logging
import json
import re
from html import escape
from typing import List, Dict, Optional
from dataclasses import dataclass, field

from langchain_core.messages import HumanMessage

from langgraph_deep_research.llm_config import llm
from langgraph_deep_research.paper_store import get_chunks, get_paper

logger = logging.getLogger(__name__)


_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "have",
    "how",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "their",
    "this",
    "to",
    "was",
    "were",
    "what",
    "when",
    "with",
}


def _terms(text: str) -> set[str]:
    """Return normalized content words for deterministic evidence matching."""
    return {
        term
        for term in re.findall(r"[a-z0-9]+", text.lower())
        if term not in _STOPWORDS and len(term) > 2
    }


def _overlap_score(claim: str, chunk_text: str) -> float:
    claim_terms = _terms(claim)
    if not claim_terms:
        return 0.0
    return len(claim_terms & _terms(chunk_text)) / len(claim_terms)


def _fallback_claims(text: str, limit: int = 50) -> List[str]:
    """Keep verification useful when claim extraction is rate-limited."""
    candidates = re.split(r"(?<=[.!?])\s+", text)
    claims = []
    for candidate in candidates:
        candidate = re.sub(r"^#+\s*", "", candidate).strip()
        if len(_terms(candidate)) < 3 or candidate.startswith(("[", "- [")):
            continue
        claims.append(candidate)
        if len(claims) >= limit:
            break
    return claims


def _dedup_claims(claims: List[str]) -> List[str]:
    """Drop claims identical modulo case/punctuation/word order, keeping order."""
    seen = set()
    unique = []
    for claim in claims:
        # Full token sequence, unfiltered: dropping short tokens would collapse
        # claims that differ only by a number or acronym.
        key = " ".join(sorted(re.findall(r"[a-z0-9]+", claim.lower())))
        if not key or key in seen:
            continue
        seen.add(key)
        unique.append(claim)
    return unique


def rank_chunks(claim: str, chunks: List[Dict], top_k: int = 5) -> List[Dict]:
    """Pick the chunks most likely relevant to a claim by keyword overlap.

    The store keeps chunks in insertion order and no embeddings are computed,
    so term overlap is the deterministic stand-in for similarity.
    """
    claim_terms = _terms(claim)
    ranked = sorted(
        enumerate(chunks),
        key=lambda item: (
            len(claim_terms & _terms(item[1].get("text", ""))),
            _overlap_score(claim, item[1].get("text", "")),
            -item[0],
        ),
        reverse=True,
    )
    return [chunk for _, chunk in ranked[:top_k]]


def build_evidence(verification: Dict, paper_meta: Dict[str, Dict]) -> List[Dict]:
    """Flatten verified claims into numbered evidence items for the report.

    Each item carries the strongest supporting chunk so the report can anchor
    inline citations to the quoted passage. Unverified claims have no chunks
    and are skipped — they must not be citable. Items are deduplicated by
    (paper_id, chunk_id): distinct claims verified by the same passage must
    produce one evidence block, not one per claim.
    """
    evidence = []
    seen_passages = set()
    for claim in verification.get("claims", []):
        chunks = claim.get("supporting_chunks") or []
        if not chunks:
            continue
        pid = claim.get("paper_id")
        meta = paper_meta.get(pid, {}) if pid else {}
        chunk = chunks[0]
        dedup_key = (pid, chunk.get("chunk_id"), chunk.get("text", "")[:500])
        if dedup_key in seen_passages:
            continue
        seen_passages.add(dedup_key)
        evidence.append(
            {
                "claim": (claim.get("text") or "")[:300],
                "paper_id": pid,
                "title": meta.get("title") or "Academic paper",
                "url": meta.get("url")
                or (f"https://arxiv.org/abs/{pid}" if pid else ""),
                "page": chunk.get("page"),
                "excerpt": chunk.get("text", ""),
            }
        )
    return [dict(item, number=number) for number, item in enumerate(evidence, start=1)]


def attach_evidence_to_report(report: str, evidence: List[Dict]) -> str:
    """Anchor [n] citations to a Cited Evidence section appended to the report.

    Browsers scroll a #cited-evidence-n link to the quoted passage; numbers
    outside the evidence range are left untouched so unrelated brackets
    (e.g. "[9]" in prose) keep their original meaning.
    """
    if not evidence:
        return report

    max_n = len(evidence)
    report = re.sub(
        r"\[(\d+)\]",
        lambda m: (
            f'<a href="#cited-evidence-{int(m.group(1))}">[{m.group(1)}]</a>'
            if 1 <= int(m.group(1)) <= max_n
            else m.group(0)
        ),
        report,
    )

    lines = ["", "---", "## Cited Evidence", ""]
    for item in evidence:
        page = f" · Page {item['page']}" if item.get("page") else ""
        lines.append(
            '<div id="cited-evidence-{n}" class="cited-evidence">'
            '<p>[{n}] <a href="{url}">{title}</a>{page}</p>'
            "<blockquote>{excerpt}</blockquote></div>".format(
                n=item["number"],
                url=escape(item.get("url", "")),
                title=escape(item.get("title", "")),
                page=escape(page),
                excerpt=escape(item.get("excerpt", "")),
            )
        )
    return report + "\n".join(lines)


@dataclass
class Claim:
    text: str
    confidence: float = 0.0
    supporting_chunks: List[Dict] = field(default_factory=list)
    contradictory_chunks: List[Dict] = field(default_factory=list)
    is_verified: bool = False
    paper_id: Optional[str] = None
    source_ids: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "confidence": self.confidence,
            "is_verified": self.is_verified,
            "paper_id": self.paper_id,
            "source_ids": self.source_ids,
            "supporting_chunks": self.supporting_chunks,
            "contradictory_chunks": self.contradictory_chunks,
            "supporting_count": len(self.supporting_chunks),
            "contradictory_count": len(self.contradictory_chunks),
        }


class ClaimExtractor:
    def extract_claims(self, text: str) -> List[str]:
        if not text or not text.strip():
            return []

        prompt = (
            "Extract only material, verifiable factual claims from the following text.\n"
            "Each claim must be a single statement that can be verified or falsified.\n"
            "Exclude headings, source lists, citation instructions, recommendations, and filler.\n"
            "Return ONLY a JSON array of strings, one claim per element.\n"
            "Do NOT include any other text.\n\n"
            f"Text:\n{text}"
        )
        try:
            response = llm.invoke([HumanMessage(content=prompt)])
            content = response.content.strip()
            if content.startswith("```"):
                content = content.strip("`").strip()
                if content.startswith("json"):
                    content = content[4:].strip()
            claims = json.loads(content)
            if isinstance(claims, list) and all(isinstance(c, str) for c in claims):
                return [c.strip() for c in claims if c.strip()]
            logger.warning(f"Unexpected claims format: {type(claims)}")
            return []
        except Exception as e:
            logger.warning(
                "Claim extraction failed; using local sentence fallback: %s", e
            )
            return _fallback_claims(text)


class ReportVerifier:
    def __init__(self):
        self.extractor = ClaimExtractor()

    def verify_report(
        self, report: str, paper_ids: List[str], max_claims: int = 50
    ) -> Dict:
        logger.info(f"Verifying report against {len(paper_ids)} papers")

        claims_text = self.extractor.extract_claims(report)
        if len(claims_text) > max_claims:
            logger.warning(
                "Capping extracted claims from %d to %d",
                len(claims_text),
                max_claims,
            )
            claims_text = claims_text[:max_claims]
        # The literature review is prepended to the report body, so near-identical
        # statements appear twice; verifying both wastes calls and duplicates evidence.
        claims_text = _dedup_claims(claims_text)
        logger.info(f"Extracted {len(claims_text)} claims from report")

        claims: List[Claim] = []
        for index, claim_text in enumerate(claims_text, start=1):
            best_paper_id = self._find_best_paper(claim_text, paper_ids)
            if best_paper_id:
                claim = self._bind_citations(claim_text, best_paper_id)
            else:
                claim = Claim(
                    text=claim_text,
                    is_verified=False,
                    confidence=0.0,
                )
            claims.append(claim)
            if index == 1 or index % 10 == 0 or index == len(claims_text):
                logger.info("Verified %d/%d claims", index, len(claims_text))

        total = len(claims)
        verified = sum(1 for c in claims if c.is_verified)
        contradictory = sum(1 for c in claims if c.contradictory_chunks)
        unverifiable = sum(
            1 for c in claims if not c.is_verified and not c.contradictory_chunks
        )

        return {
            "total_claims": total,
            "verified_claims": verified,
            "unverifiable_claims": unverifiable,
            "claims_with_contradictions": contradictory,
            "claim_accuracy": verified / total if total > 0 else 0.0,
            "claims": [c.to_dict() for c in claims],
            "raw_claims": [c.text for c in claims],
            "verification_method": "deterministic_keyword_evidence",
            "llm_verification_calls": 0,
        }

    def _find_best_paper(self, claim: str, paper_ids: List[str]) -> Optional[str]:
        if not paper_ids:
            return None

        claim_terms = _terms(claim)
        best_id = None
        best_score = 0.0

        for pid in paper_ids:
            paper = get_paper(pid)
            if not paper:
                continue
            paper_terms = _terms(
                f"{paper.get('title') or ''} {paper.get('summary') or ''}"
            )
            overlap = len(claim_terms & paper_terms)
            score = overlap / max(len(claim_terms), 1)
            if score > best_score:
                best_score = score
                best_id = pid

        if best_id and best_score >= 0.15:
            return best_id
        return None

    def _bind_citations(self, claim: str, paper_id: str, top_k: int = 5) -> Claim:
        claim_obj = Claim(text=claim, paper_id=paper_id)

        chunks = get_chunks(paper_id)
        if not chunks:
            return claim_obj

        for chunk in rank_chunks(claim, chunks, min(top_k, 3)):
            score = _overlap_score(claim, chunk["text"])
            if score < 0.15:
                continue
            entry = {
                "text": chunk["text"][:500],
                "chunk_index": chunk.get("chunk_index"),
                "chunk_id": chunk.get("chunk_id"),
                "paper_id": paper_id,
                "page": None,
            }
            if chunk.get("chunk_meta") and isinstance(chunk["chunk_meta"], dict):
                entry["page"] = chunk["chunk_meta"].get("page_number")

            if score >= 0.15:
                claim_obj.supporting_chunks.append({**entry, "score": score})
                claim_obj.source_ids.append(chunk.get("chunk_id"))

        claim_obj.is_verified = len(claim_obj.supporting_chunks) > 0
        if claim_obj.supporting_chunks:
            avg_score = sum(c.get("score", 0) for c in claim_obj.supporting_chunks)
            claim_obj.confidence = min(
                avg_score / len(claim_obj.supporting_chunks), 1.0
            )

        return claim_obj

    def _judge_relation(self, claim: str, chunk_text: str) -> str:
        """Keep the legacy seam without making a network request per chunk."""
        return "supports" if _overlap_score(claim, chunk_text) >= 0.15 else "unrelated"

    def generate_citation_report(self, verification: Dict) -> str:
        total = verification["total_claims"]
        verified = verification["verified_claims"]
        unverifiable = verification["unverifiable_claims"]
        contradictory = verification["claims_with_contradictions"]
        accuracy = verification["claim_accuracy"]

        lines = [
            "## Citation Verification Report\n",
            f"- **Total claims extracted**: {total}",
            f"- **Verified**: {verified} ({accuracy * 100:.0f}%)"
            if total > 0
            else "- **Verified**: 0",
            f"- **Unverifiable**: {unverifiable}",
            f"- **Contradictions found**: {contradictory}",
            "",
        ]

        unverified_claims = [
            c
            for c in verification["claims"]
            if not c["is_verified"] and c["contradictory_count"] == 0
        ]
        if unverified_claims:
            lines.append("### Unverified Claims")
            lines.append("These claims could not be traced to supporting evidence:")
            lines.append("")
            for c in unverified_claims:
                lines.append(f'- "{c["text"][:200]}"')

        contradictory_claims = [
            c for c in verification["claims"] if c["contradictory_count"] > 0
        ]
        if contradictory_claims:
            lines.append("")
            lines.append("### Contradictions Detected")
            lines.append("These claims have evidence that contradicts them:")
            lines.append("")
            for c in contradictory_claims:
                lines.append(f'- "{c["text"][:200]}"')

        lines.append("")
        lines.append("### Verification Methodology")
        lines.append(
            "Each claim was checked against the most relevant paper chunks "
            "using normalized keyword overlap. Claims without sufficient "
            "supporting overlap are marked unverified. Contradiction detection "
            "requires human review or a separately budgeted batch judge."
        )

        return "\n".join(lines)
