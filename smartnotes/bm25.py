from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, List

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall((text or "").lower())


@dataclass(frozen=True)
class BM25Params:
    k1: float = 1.5
    b: float = 0.75


class BM25Index:
    """
    Tiny BM25 implementation for small corpora (notes).
    Dependency-free and good enough for hybrid retrieval.
    """

    def __init__(self, docs: Iterable[str], params: BM25Params | None = None):
        self.params = params or BM25Params()
        self.docs = list(docs)
        self.doc_tokens = [tokenize(d) for d in self.docs]
        self.doc_lens = [len(t) for t in self.doc_tokens]
        self.avgdl = (sum(self.doc_lens) / len(self.doc_lens)) if self.doc_lens else 0.0

        df = Counter()
        for toks in self.doc_tokens:
            df.update(set(toks))
        self.df = df
        self.N = len(self.docs)

    def _idf(self, term: str) -> float:
        n_q = self.df.get(term, 0)
        return math.log(1.0 + (self.N - n_q + 0.5) / (n_q + 0.5))

    def scores(self, query: str) -> List[float]:
        q_terms = tokenize(query)
        if not q_terms or self.N == 0:
            return [0.0] * self.N

        k1 = self.params.k1
        b = self.params.b
        avgdl = self.avgdl or 1.0

        scores = [0.0] * self.N
        for i, toks in enumerate(self.doc_tokens):
            if not toks:
                continue
            tf = Counter(toks)
            dl = self.doc_lens[i]
            denom_norm = k1 * (1.0 - b + b * (dl / avgdl))

            s = 0.0
            for t in q_terms:
                f = tf.get(t, 0)
                if f <= 0:
                    continue
                s += self._idf(t) * (f * (k1 + 1.0)) / (f + denom_norm)
            scores[i] = s
        return scores
