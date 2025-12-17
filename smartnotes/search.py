from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

from .embeddings import encode_texts


NoteLike = Union[Dict[str, Any], str]


def to_uniform_notes(notes_raw: Sequence[NoteLike]) -> List[Dict[str, Any]]:
    """
    Normalize notes into a list[dict] with at least:
      - content: str
      - category: str
      - tags: list[str]

    Supports:
      - list[dict]
      - list[str]
      - mixed lists (dict + str)  ✅ (fixes your failing test)
    """
    out: List[Dict[str, Any]] = []
    for item in notes_raw:
        if isinstance(item, dict):
            content = str(item.get("content", ""))
            category = str(item.get("category", "general"))
            tags = item.get("tags", [])
            if not isinstance(tags, list):
                tags = []
            out.append(
                {
                    "content": content,
                    "category": category,
                    "tags": tags,
                    **{
                        k: v
                        for k, v in item.items()
                        if k not in {"content", "category", "tags"}
                    },
                }
            )
        else:
            out.append({"content": str(item), "category": "general", "tags": []})
    return out


def compute_embeddings(
    notes_or_texts: Sequence[NoteLike], device: str = "cpu"
) -> np.ndarray:
    """
    Compute embeddings for either:
      - list[dict] notes (uses note['content'])
      - list[str] texts
      - mixed lists
    """
    if not notes_or_texts:
        return np.zeros((0, 384), dtype=np.float32)

    notes = to_uniform_notes(notes_or_texts)
    texts = [n.get("content", "") for n in notes]
    return encode_texts(texts, device=device, normalize=True).astype(np.float32)


def _passes_filters(
    note: Dict[str, Any], category: Optional[str], required_tags: Optional[List[str]]
) -> bool:
    if category and str(note.get("category", "")).lower() != category.lower():
        return False
    if required_tags:
        tags = note.get("tags", [])
        tags_l = {str(t).lower() for t in tags} if isinstance(tags, list) else set()
        for rt in required_tags:
            if str(rt).lower() not in tags_l:
                return False
    return True


def cosine_search(
    query: str,
    notes: Sequence[NoteLike],
    note_embs: Optional[np.ndarray] = None,
    top_k: int = 5,
    min_similarity: float = 0.0,
    category: Optional[str] = None,
    required_tags: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """
    Dense retrieval via cosine similarity.
    Signature keeps `notes` and `note_embs` ✅ (fixes your failing test)
    """
    notes_u = to_uniform_notes(notes)

    if note_embs is None:
        note_embs = compute_embeddings(notes_u, device="cpu")

    if note_embs.size == 0:
        return []

    q_emb = encode_texts([query], device="cpu", normalize=True).astype(
        np.float32
    )  # (1, d)
    sims_all = (note_embs @ q_emb[0]).astype(np.float32)  # (n,)

    candidates: List[Dict[str, Any]] = []
    for i, n in enumerate(notes_u):
        if not _passes_filters(n, category, required_tags):
            continue
        sim = float(sims_all[i])
        if sim < float(min_similarity):
            continue
        candidates.append(
            {
                "index": i,
                "note": n,
                "similarity": sim,
                "score": sim,  # keep UI simple
            }
        )

    candidates.sort(key=lambda x: x["score"], reverse=True)
    return candidates[:top_k]


# ------------------------
# BM25 (sparse retrieval)
# ------------------------

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def _tokenize(text: str) -> List[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text or "")]


@dataclass
class BM25Index:
    token_lists: List[List[str]]
    doc_freq: Dict[str, int]
    doc_lens: List[int]
    avgdl: float
    n_docs: int


def build_bm25_index(notes: Sequence[NoteLike]) -> BM25Index:
    notes_u = to_uniform_notes(notes)

    token_lists: List[List[str]] = []
    doc_freq: Dict[str, int] = {}
    doc_lens: List[int] = []

    for n in notes_u:
        toks = _tokenize(str(n.get("content", "")))
        token_lists.append(toks)
        doc_lens.append(len(toks))

        seen = set(toks)
        for tok in seen:
            doc_freq[tok] = doc_freq.get(tok, 0) + 1

    n_docs = len(token_lists)
    avgdl = (sum(doc_lens) / n_docs) if n_docs else 0.0
    return BM25Index(
        token_lists=token_lists,
        doc_freq=doc_freq,
        doc_lens=doc_lens,
        avgdl=avgdl,
        n_docs=n_docs,
    )


def _bm25_scores(
    query: str,
    bm25: BM25Index,
    k1: float = 1.5,
    b: float = 0.75,
) -> np.ndarray:
    q_toks = _tokenize(query)
    if not q_toks or bm25.n_docs == 0:
        return np.zeros((bm25.n_docs,), dtype=np.float32)

    # query term frequencies
    q_tf: Dict[str, int] = {}
    for t in q_toks:
        q_tf[t] = q_tf.get(t, 0) + 1

    scores = np.zeros((bm25.n_docs,), dtype=np.float32)

    for tok, _ in q_tf.items():
        df = bm25.doc_freq.get(tok, 0)
        if df == 0:
            continue
        # Okapi BM25 IDF
        idf = math.log(1.0 + (bm25.n_docs - df + 0.5) / (df + 0.5))

        for i in range(bm25.n_docs):
            doc_toks = bm25.token_lists[i]
            if not doc_toks:
                continue
            tf = doc_toks.count(tok)
            if tf == 0:
                continue

            dl = bm25.doc_lens[i]
            denom = tf + k1 * (1.0 - b + b * (dl / (bm25.avgdl + 1e-8)))
            scores[i] += float(idf) * (tf * (k1 + 1.0) / (denom + 1e-8))

    return scores.astype(np.float32)


def bm25_search(
    query: str,
    notes: Sequence[NoteLike],
    bm25_index: Optional[BM25Index] = None,
    top_k: int = 5,
    category: Optional[str] = None,
    required_tags: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    notes_u = to_uniform_notes(notes)
    idx = bm25_index or build_bm25_index(notes_u)

    raw = _bm25_scores(query, idx)
    if raw.size == 0:
        return []

    candidates: List[Dict[str, Any]] = []
    for i, n in enumerate(notes_u):
        if not _passes_filters(n, category, required_tags):
            continue
        s = float(raw[i])
        if s <= 0.0:
            continue
        candidates.append(
            {
                "index": i,
                "note": n,
                "bm25": s,
                "score": s,
            }
        )

    candidates.sort(key=lambda x: x["score"], reverse=True)
    return candidates[:top_k]


def _minmax_norm(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return x
    mn = float(np.min(x))
    mx = float(np.max(x))
    if mx <= mn:
        return np.zeros_like(x, dtype=np.float32)
    return ((x - mn) / (mx - mn)).astype(np.float32)


def hybrid_search(
    query: str,
    notes: Sequence[NoteLike],
    note_embs: Optional[np.ndarray] = None,
    bm25_index: Optional[BM25Index] = None,
    bm25_weight: float = 0.35,
    top_k: int = 5,
    min_similarity: float = 0.0,
    category: Optional[str] = None,
    required_tags: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    notes_u = to_uniform_notes(notes)

    if note_embs is None:
        note_embs = compute_embeddings(notes_u, device="cpu")

    idx = bm25_index or build_bm25_index(notes_u)

    # filter first → candidate indices
    cand_ix: List[int] = [
        i for i, n in enumerate(notes_u) if _passes_filters(n, category, required_tags)
    ]
    if not cand_ix:
        return []

    # dense
    q_emb = encode_texts([query], device="cpu", normalize=True).astype(np.float32)
    dense_all = (note_embs @ q_emb[0]).astype(np.float32)
    dense = dense_all[cand_ix]
    dense = np.maximum(dense, 0.0)  # clip negative cosine

    # sparse
    bm25_all = _bm25_scores(query, idx)
    bm25 = bm25_all[cand_ix]

    # normalize + combine
    dense_n = _minmax_norm(dense)
    bm25_n = _minmax_norm(bm25)
    w = float(np.clip(bm25_weight, 0.0, 1.0))

    combo = (1.0 - w) * dense_n + w * bm25_n

    # apply min_similarity on raw dense sim (not normalized)
    results: List[Dict[str, Any]] = []
    for j, i in enumerate(cand_ix):
        sim = float(dense[j])
        if sim < float(min_similarity):
            continue
        results.append(
            {
                "index": i,
                "note": notes_u[i],
                "similarity": sim,
                "bm25": float(bm25[j]),
                "score": float(combo[j]),
            }
        )

    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_k]


def search_notes(
    query: str,
    notes: Sequence[NoteLike],
    note_embs: Optional[np.ndarray] = None,
    bm25_index: Optional[BM25Index] = None,
    mode: str = "hybrid",
    bm25_weight: float = 0.35,
    top_k: int = 5,
    min_similarity: float = 0.0,
    category: Optional[str] = None,
    required_tags: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    mode_l = (mode or "hybrid").lower().strip()
    if mode_l == "dense":
        return cosine_search(
            query=query,
            notes=notes,
            note_embs=note_embs,
            top_k=top_k,
            min_similarity=min_similarity,
            category=category,
            required_tags=required_tags,
        )
    if mode_l == "bm25":
        return bm25_search(
            query=query,
            notes=notes,
            bm25_index=bm25_index,
            top_k=top_k,
            category=category,
            required_tags=required_tags,
        )
    # default: hybrid
    return hybrid_search(
        query=query,
        notes=notes,
        note_embs=note_embs,
        bm25_index=bm25_index,
        bm25_weight=bm25_weight,
        top_k=top_k,
        min_similarity=min_similarity,
        category=category,
        required_tags=required_tags,
    )
