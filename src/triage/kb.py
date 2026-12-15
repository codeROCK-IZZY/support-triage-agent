"""The help centre and a small BM25 search over it."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

KB_DIR = Path(__file__).resolve().parents[2] / "data" / "kb"
TOKEN = re.compile(r"[a-z0-9]+")
STOP = frozenset(
    [
        "a",
        "an",
        "the",
        "to",
        "of",
        "in",
        "on",
        "for",
        "and",
        "or",
        "is",
        "it",
        "i",
        "my",
        "me",
        "we",
        "our",
        "you",
        "your",
        "this",
        "that",
        "with",
        "be",
        "can",
        "do",
        "how",
    ]
)


def tokens(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP]


@dataclass(frozen=True)
class Article:
    slug: str
    title: str
    keywords: str
    answer: str

    @property
    def text(self) -> str:
        return f"{self.title} {self.title} {self.keywords} {self.keywords} {self.answer}"


def load(kb_dir: Path = KB_DIR) -> dict[str, Article]:
    out: dict[str, Article] = {}
    for path in sorted(kb_dir.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        title = raw.splitlines()[0].lstrip("# ").strip()
        kw = re.search(r"^Keywords:\s*(.+)$", raw, re.M)
        ans = raw.split("## Answer", 1)[1].strip() if "## Answer" in raw else ""
        out[path.stem] = Article(path.stem, title, kw[1] if kw else "", ans)
    return out


class BM25:
    def __init__(self, articles: dict[str, Article], k1: float = 1.4, b: float = 0.75):
        self.slugs = list(articles)
        self.docs = [tokens(a.text) for a in articles.values()]
        self.tf = [Counter(d) for d in self.docs]
        self.avgdl = sum(len(d) for d in self.docs) / max(1, len(self.docs))
        df: Counter[str] = Counter()
        for d in self.docs:
            df.update(set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.k1, self.b = k1, b

    def search(self, query: str, k: int = 3) -> list[tuple[str, float]]:
        q = tokens(query)
        scores = []
        for i, tf in enumerate(self.tf):
            dl = len(self.docs[i])
            s = 0.0
            for t in q:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            scores.append((self.slugs[i], s))
        return sorted(scores, key=lambda x: -x[1])[:k]
