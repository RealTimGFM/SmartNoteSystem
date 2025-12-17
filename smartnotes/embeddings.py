from __future__ import annotations

from typing import Optional

import numpy as np
from sentence_transformers import SentenceTransformer


# Cache a single model instance in-memory.
_MODEL: Optional[SentenceTransformer] = None
_MODEL_DEVICE: Optional[str] = None


def get_model(device: str = "cpu") -> SentenceTransformer:
    """Load (and cache) the SentenceTransformer on a specific device.

    The explicit device argument helps avoid some edge-case initialization issues
    (e.g., 'meta tensor' problems) seen with certain torch/transformers combos.
    """
    global _MODEL, _MODEL_DEVICE

    if _MODEL is None or _MODEL_DEVICE != device:
        _MODEL = SentenceTransformer("all-MiniLM-L6-v2", device=device)
        _MODEL_DEVICE = device

    return _MODEL


def encode_texts(texts: list[str], device: str = "cpu", normalize: bool = True) -> np.ndarray:
    model = get_model(device=device)

    # convert_to_numpy keeps downstream code simple.
    vecs = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=normalize,
        show_progress_bar=False,
    )

    return np.asarray(vecs, dtype=np.float32)
