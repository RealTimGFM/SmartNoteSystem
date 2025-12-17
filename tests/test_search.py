import numpy as np
import smartnotes.search as s


def test_to_uniform_notes():
    notes = s.to_uniform_notes([{"content": "A", "category": "C", "tags": ["t"]}, "B"])
    assert notes[0]["content"] == "A"
    assert notes[0]["category"] == "C"
    assert notes[0]["tags"] == ["t"]
    assert notes[1]["content"] == "B"
    assert notes[1]["category"] == "general"
    assert notes[1]["tags"] == []


def test_cosine_search_filters(monkeypatch):
    def fake_encode(texts, device="cpu", normalize=True):
        if len(texts) == 1:
            v = np.zeros((1, 3), dtype=np.float32)
            v[0, 0] = 1.0
            return v
        return np.zeros((len(texts), 3), dtype=np.float32)

    monkeypatch.setattr(s, "encode_texts", fake_encode)

    notes = [
        {"content": "A", "category": "X", "tags": ["python"]},
        {"content": "B", "category": "Y", "tags": ["sql"]},
    ]
    note_embs = np.array([[1.0, 0.0, 0.0], [0.1, 0.0, 0.0]], dtype=np.float32)

    res = s.cosine_search(
        query="q",
        notes=notes,
        note_embs=note_embs,
        top_k=5,
        min_similarity=0.2,
        category="X",
        required_tags=["python"],
    )

    assert len(res) == 1
    assert res[0]["note"]["content"] == "A"
