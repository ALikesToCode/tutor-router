"""General agent: answer only from retrieved passages, with checked verbatim quotes."""

from __future__ import annotations

from typing import Any

from ..llm import LLM, LLMError, extract_json
from ..retrieval import BM25Index, Hit, normalize, tokens
from ..schemas import CheckReport, Draft, Route
from .base import retry_note

GENERAL_PROMPT = """You answer a student's question using ONLY the numbered passages given. \
Reply with ONE JSON object and nothing else:
{"supported": true or false, "answer": "2 to 5 sentences", \
"citations": [{"id": "passage id", "quote": "words copied exactly from that passage"}]}

Rules:
- Every claim in the answer must come from a cited passage. Cite 1 to 3 passages.
- Each quote must be copied word for word from its passage (at least 5 words) and must \
support the answer.
- If the passages do not answer the question, reply {"supported": false, "answer": "", \
"citations": []}. Do not use outside knowledge."""

NOT_SURE = "I'm not sure. None of the documents I can search answers this, so I won't guess."
MIN_QUOTE_WORDS = 5
MIN_COVERAGE = 0.5


def _passages_block(hits: list[Hit]) -> str:
    return "\n\n".join(f"[{h.passage.id}] ({h.passage.title})\n{h.passage.text}" for h in hits)


class GeneralAgent:
    name: Route = "general"

    def __init__(
        self, llm: LLM, index: BM25Index, *, top_k: int = 4, min_score: float = 2.0
    ) -> None:
        self.llm = llm
        self.index = index
        self.top_k = top_k
        self.min_score = min_score

    def draft(
        self,
        question: str,
        *,
        tests: list[str] | None = None,
        feedback: str | None = None,
        previous: Draft | None = None,
    ) -> Draft:
        hits = self.index.search(question, self.top_k)
        retrieved = [{"id": h.passage.id, "title": h.passage.title, "score": h.score} for h in hits]
        if not hits or hits[0].score < self.min_score:
            best = f"{hits[0].score:.2f}" if hits else "none"
            return Draft(
                answer=NOT_SURE,
                artifacts={
                    "retrieved": retrieved,
                    "abstain_reason": f"best retrieval score {best} is below {self.min_score:g}",
                },
                abstain=True,
            )
        previous_reply = previous.artifacts.get("raw") if previous else None
        user = f"Passages:\n\n{_passages_block(hits)}\n\nQuestion: {question}"
        reply = self.llm.complete(
            [
                {"role": "system", "content": GENERAL_PROMPT},
                {"role": "user", "content": user + retry_note(feedback, previous_reply)},
            ]
        )
        data = extract_json(reply.text)
        citations = data.get("citations") or []
        if not isinstance(citations, list):
            raise LLMError("'citations' must be a list")
        supported = data.get("supported", True) is not False and bool(
            str(data.get("answer", "")).strip()
        )
        if not supported:
            return Draft(
                answer=NOT_SURE,
                artifacts={
                    "retrieved": retrieved,
                    "abstain_reason": "the model found no passage that answers the question",
                    "raw": reply.text,
                },
                model=reply.model,
                abstain=True,
            )
        clean = [
            {"id": str(c.get("id", "")), "quote": str(c.get("quote", ""))}
            for c in citations
            if isinstance(c, dict)
        ]
        return Draft(
            answer=str(data["answer"]).strip(),
            artifacts={"citations": clean, "retrieved": retrieved, "raw": reply.text},
            model=reply.model,
        )

    def check(self, draft: Draft, *, question: str, tests: list[str] | None = None) -> CheckReport:
        if draft.abstain:
            reason = draft.artifacts.get("abstain_reason", "no supporting passage")
            return CheckReport(
                name="retrieval",
                passed=True,
                score=1.0,
                summary=f"no supporting passage ({reason}); answered 'not sure'",
            )
        citations: list[dict[str, Any]] = draft.artifacts.get("citations", [])
        retrieved_ids = {r["id"] for r in draft.artifacts.get("retrieved", [])}
        details: list[str] = []
        good: list[str] = []
        if not citations:
            details.append("the answer cites no passage")
        for c in citations:
            passage = self.index.by_id.get(c["id"])
            if passage is None or c["id"] not in retrieved_ids:
                details.append(f"cites {c['id']!r}, which was not among the retrieved passages")
                continue
            quote = normalize(c["quote"])
            if len(quote.split()) < MIN_QUOTE_WORDS:
                details.append(f"quote for {c['id']} is shorter than {MIN_QUOTE_WORDS} words")
                continue
            if quote not in normalize(passage.text):
                details.append(
                    f"quote for {c['id']} does not appear in that passage: {c['quote'][:120]!r}"
                )
                continue
            good.append(c["id"])
        cited_text = " ".join(self.index.by_id[i].text for i in good)
        answer_terms = set(tokens(draft.answer))
        support_terms = set(tokens(cited_text)) | set(tokens(question))
        coverage = len(answer_terms & support_terms) / len(answer_terms) if answer_terms else 0.0
        if good and coverage < MIN_COVERAGE:
            details.append(
                f"only {coverage:.0%} of the answer's content words appear in the cited passages "
                f"(need {MIN_COVERAGE:.0%}); the answer may add claims the passages do not make"
            )
        draft.artifacts["grounding"] = {"verified_citations": good, "coverage": round(coverage, 3)}
        passed = bool(good) and len(good) == len(citations) and coverage >= MIN_COVERAGE
        parts = (len(good) / len(citations) if citations else 0.0) + min(
            1.0, coverage / MIN_COVERAGE
        )
        summary = (
            f"{len(good)}/{len(citations)} citations quote their passage verbatim; "
            f"{coverage:.0%} of answer words are in the cited passages"
        )
        return CheckReport(
            name="citations",
            passed=passed,
            score=round(parts / 2, 3),
            summary=summary,
            details=details,
        )
