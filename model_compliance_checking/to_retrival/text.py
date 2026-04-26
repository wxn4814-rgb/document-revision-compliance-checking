from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, Sequence


_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_\-.]{1,}|\d+(?:\.\d+)*|[\u4e00-\u9fff]{1}")


def normalize_text(text: object) -> str:
    return " ".join(str(text or "").replace("\u3000", " ").split()).strip()


def normalize_for_match(text: object) -> str:
    return re.sub(r"\s+", "", normalize_text(text).lower())


def unique_keep_order(values: Iterable[object]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = normalize_text(value)
        if not text or text in seen:
            continue
        out.append(text)
        seen.add(text)
    return out


def tokenize(text: object) -> list[str]:
    raw = normalize_text(text).lower()
    if not raw:
        return []
    tokens = [match.group(0) for match in _WORD_RE.finditer(raw)]
    zh = "".join(ch for ch in raw if "\u4e00" <= ch <= "\u9fff")
    if len(zh) >= 2:
        tokens.extend(zh[i : i + 2] for i in range(len(zh) - 1))
    if len(zh) >= 3:
        tokens.extend(zh[i : i + 3] for i in range(len(zh) - 2))
    return tokens


def term_coverage(text: object, terms: Sequence[str]) -> float:
    clean_terms = unique_keep_order(terms)
    if not clean_terms:
        return 0.0
    hay = normalize_for_match(text)
    if not hay:
        return 0.0
    hits = 0
    for term in clean_terms:
        term_norm = normalize_for_match(term)
        if term_norm and term_norm in hay:
            hits += 1
    return hits / len(clean_terms)


def token_overlap(a: object, b: object) -> float:
    return token_overlap_tokens(tokenize(a), tokenize(b))


def token_overlap_tokens(left_tokens: Iterable[str], right_tokens: Iterable[str]) -> float:
    ta = set(left_tokens)
    tb = set(right_tokens)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


@dataclass
class BM25Scorer:
    documents: list[str]
    k1: float = 1.5
    b: float = 0.75
    _tokens: list[list[str]] = field(init=False, default_factory=list)
    _doc_freq: Counter[str] = field(init=False, default_factory=Counter)
    _avg_len: float = field(init=False, default=0.0)

    def __post_init__(self) -> None:
        self._tokens = [tokenize(document) for document in self.documents]
        for tokens in self._tokens:
            self._doc_freq.update(set(tokens))
        self._avg_len = sum(len(tokens) for tokens in self._tokens) / max(1, len(self._tokens))

    def score(self, query: object, doc_index: int) -> float:
        return self.score_tokens(tokenize(query), doc_index)

    def score_tokens(self, query_terms: Sequence[str], doc_index: int) -> float:
        if doc_index < 0 or doc_index >= len(self._tokens):
            return 0.0
        if not query_terms:
            return 0.0
        doc_terms = self._tokens[doc_index]
        if not doc_terms:
            return 0.0
        tf = Counter(doc_terms)
        doc_len = len(doc_terms)
        n_docs = max(1, len(self._tokens))
        total = 0.0
        for term in set(query_terms):
            df = self._doc_freq.get(term, 0)
            if df <= 0:
                continue
            idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
            freq = tf.get(term, 0)
            denom = freq + self.k1 * (1 - self.b + self.b * doc_len / max(1.0, self._avg_len))
            total += idf * (freq * (self.k1 + 1)) / max(1e-9, denom)
        return total

    def normalized_score(self, query: object, doc_index: int) -> float:
        return self.normalized_score_tokens(tokenize(query), doc_index)

    def normalized_score_tokens(self, query_terms: Sequence[str], doc_index: int) -> float:
        raw = self.score_tokens(query_terms, doc_index)
        return 1.0 - math.exp(-raw / 4.0)
