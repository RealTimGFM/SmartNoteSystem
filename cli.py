import argparse
from pathlib import Path

from smartnotes.search import compute_embeddings, cosine_search, to_uniform_notes
from smartnotes.storage import load_notes


def _parse_tags_csv(s: str) -> list[str]:
    return [t.strip() for t in (s or "").split(",") if t.strip()]


def main():
    ap = argparse.ArgumentParser(description="Semantic search over notes (CLI)")
    ap.add_argument("--query", required=True, help="Your search query")
    ap.add_argument("--top_k", type=int, default=5, help="Number of results")
    ap.add_argument(
        "--min_similarity",
        type=float,
        default=0.0,
        help="Min cosine similarity (e.g., 0.35)",
    )
    ap.add_argument("--category", default="", help="Filter by category (exact match)")
    ap.add_argument(
        "--tags", default="", help="Required tags (comma-separated, AND logic)"
    )
    ap.add_argument(
        "--data",
        default=str(Path(__file__).resolve().parent / "data" / "notes.json"),
        help="Path to notes.json",
    )
    args = ap.parse_args()

    notes = to_uniform_notes(load_notes(args.data))
    embs = compute_embeddings(notes)

    category = args.category.strip() or None
    tags = _parse_tags_csv(args.tags) or None

    results = cosine_search(
        args.query,
        notes,
        embs,
        top_k=args.top_k,
        min_similarity=args.min_similarity,
        category=category,
        required_tags=tags,
    )

    for i, r in enumerate(results, 1):
        note = r["note"]
        print(
            f"\n{i}. sim={r['similarity']:.3f} | cat={note.get('category')} | tags={','.join(note.get('tags', []))}"
        )
        print(note["content"])


if __name__ == "__main__":
    main()
