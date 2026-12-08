"""A small BM25 index over Markdown notes, split into paragraph passages."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

STOPWORDS = frozenset(
    """
    a about above after again against all also am an and any are as at be because been
    before being below between both but by can could did do does doing down during each
    few for from further had has have having he her here hers him his how i if in into is
    it its itself just me more most my no nor not now of off on once only or other our
    out over own same she should so some such than that the their them then there these
    they this those through to too under until up very was we were what when where which
    while who whom why will with would you your yours explain describe tell please give
    used use called mean means
    """.split()
)
_WORD = re.compile(r"[a-z0-9]+")


def _stem(word: str) -> str:
    for suffix in ("ies", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3 and not word.endswith("ss"):
            return word[: -len(suffix)] + ("y" if suffix == "ies" else "")
    return word


def tokens(text: str) -> list[str]:
    """Content words, de-pluralised and cut to 7 letters so word forms meet
    (mitochondria and mitochondrion, evaporate and evaporation)."""
    return [_stem(w)[:7] for w in _WORD.findall(text.lower()) if w not in STOPWORDS]


def normalize(text: str) -> str:
    """Lowercase, straighten quotes and collapse punctuation and whitespace, for quote matching."""
    text = text.lower().replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    return " ".join(re.findall(r"[a-z0-9']+", text))


@dataclass(frozen=True)
class Passage:
    id: str
    doc: str
    title: str
    text: str


@dataclass(frozen=True)
class Hit:
    passage: Passage
    score: float


def load_passages(docs_dir: Path) -> list[Passage]:
    passages: list[Passage] = []
    for path in sorted(docs_dir.glob("*.md")):
        lines = path.read_text(encoding="utf-8").strip().splitlines()
        title = lines[0].lstrip("# ").strip() if lines and lines[0].startswith("#") else path.stem
        body = "\n".join(lines[1:] if lines and lines[0].startswith("#") else lines)
        paragraphs = [" ".join(p.split()) for p in re.split(r"\n\s*\n", body) if p.strip()]
        for n, paragraph in enumerate(paragraphs, start=1):
            passages.append(Passage(f"{path.stem}#{n}", path.stem, title, paragraph))
    return passages


class BM25Index:
    def __init__(self, passages: list[Passage], *, k1: float = 1.4, b: float = 0.75) -> None:
        self.passages = passages
        self.k1, self.b = k1, b
        self._docs = [Counter(tokens(p.title + " " + p.text)) for p in passages]
        self._lengths = [sum(d.values()) for d in self._docs]
        self._avg = sum(self._lengths) / len(self._lengths) if passages else 0.0
        df: Counter[str] = Counter()
        for doc in self._docs:
            df.update(doc.keys())
        n = len(passages)
        self._idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.by_id = {p.id: p for p in passages}

    @classmethod
    def from_dir(cls, docs_dir: Path) -> BM25Index:
        return cls(load_passages(docs_dir))

    def search(self, query: str, k: int = 4) -> list[Hit]:
        terms = set(tokens(query))
        hits: list[Hit] = []
        for passage, doc, length in zip(self.passages, self._docs, self._lengths, strict=True):
            score = 0.0
            for term in terms:
                tf = doc.get(term, 0)
                if tf:
                    norm = tf + self.k1 * (1 - self.b + self.b * length / (self._avg or 1))
                    score += self._idf[term] * tf * (self.k1 + 1) / norm
            if score > 0:
                hits.append(Hit(passage, round(score, 3)))
        hits.sort(key=lambda h: (-h.score, h.passage.id))
        return hits[:k]
