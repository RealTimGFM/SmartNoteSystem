from __future__ import annotations

import re
from typing import List

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_MULTISPACE_RE = re.compile(r"[ \t]+")


def _normalize(text: str) -> str:
    # Keep newlines (for paragraph splitting), but normalize spaces.
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _MULTISPACE_RE.sub(" ", text)
    return text.strip()


def _split_paragraphs(text: str) -> List[str]:
    # Split on 2+ newlines to preserve intentional paragraph breaks.
    parts = re.split(r"\n{2,}", text)
    return [p.strip() for p in parts if p.strip()]


def _split_sentences(paragraph: str) -> List[str]:
    # Simple sentence splitting that works reasonably well for notes.
    paragraph = paragraph.replace("\n", " ").strip()
    if not paragraph:
        return []
    return [s.strip() for s in _SENT_SPLIT_RE.split(paragraph) if s.strip()]


def chunk_text(
    text: str,
    *,
    max_words: int = 120,
    overlap_words: int = 20,
    respect_sentences: bool = True,
) -> List[str]:
    """
    Chunk text into overlapping windows.

    - respect_sentences=True tries to keep sentence boundaries.
    - overlap_words keeps context so embeddings don’t lose meaning.

    Returns list of chunk strings (non-empty).
    """
    if not isinstance(text, str):
        text = str(text)

    text = _normalize(text)
    if not text:
        return []

    max_words = max(10, int(max_words))
    overlap_words = max(0, int(overlap_words))
    overlap_words = min(overlap_words, max_words - 1)

    segments: List[str] = []
    for p in _split_paragraphs(text) or [text]:
        if respect_sentences:
            segments.extend(_split_sentences(p) or [p.strip()])
        else:
            segments.append(p.strip())

    segments = [s for s in segments if s]
    if not segments:
        return [text]

    chunks: List[str] = []
    cur: List[str] = []
    cur_words = 0

    def flush():
        nonlocal cur, cur_words
        if not cur:
            return
        chunk = " ".join(cur).strip()
        if chunk:
            chunks.append(chunk)

        # overlap seed
        if overlap_words > 0:
            words = chunk.split()
            seed = " ".join(words[-overlap_words:])
            cur = [seed] if seed else []
            cur_words = len(seed.split()) if seed else 0
        else:
            cur, cur_words = [], 0

    for seg in segments:
        seg_words = len(seg.split())
        if cur and (cur_words + seg_words) > max_words:
            flush()

        cur.append(seg)
        cur_words += seg_words

        # If a single segment is huge, hard split.
        if cur_words > max_words * 2:
            hard = " ".join(cur).split()
            cur, cur_words = [], 0
            i = 0
            while i < len(hard):
                end = min(len(hard), i + max_words)
                chunk = " ".join(hard[i:end]).strip()
                if chunk:
                    chunks.append(chunk)
                i = end - overlap_words if overlap_words > 0 else end

    if cur:
        flush()

    # De-dup accidental identical neighbors (can happen on tiny texts with overlap).
    deduped: List[str] = []
    for c in chunks:
        if not deduped or deduped[-1] != c:
            deduped.append(c)
    return deduped


def chunk_note(note_text: str, max_words: int = 120) -> List[str]:
    """
    Backwards-compatible wrapper used by the UI/CLI.
    """
    return chunk_text(
        note_text, max_words=max_words, overlap_words=max(10, max_words // 6)
    )
