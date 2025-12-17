from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from smartnotes.search import (
    build_bm25_index,
    compute_embeddings,
    search_notes,
    to_uniform_notes,
)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def case_hit(results: List[Dict[str, Any]], expected: Dict[str, Any]) -> bool:
    """
    Eval case supports:
      - expected_text_contains: list[str]
      - expected_category: str (optional)

    A hit occurs if ANY returned note contains ANY substring AND matches category (if set).
    """
    contains = expected.get("expected_text_contains") or []
    expected_cat = expected.get("expected_category")

    for r in results:
        note = r.get("note", {}) or {}
        content = (note.get("content") or "").lower()

        if expected_cat:
            if str(note.get("category", "")) != str(expected_cat):
                continue

        if not contains:
            return True

        for s in contains:
            if str(s).lower() in content:
                return True

    return False


def expected_strings_exist_in_corpus(
    notes_uniform: List[Dict[str, Any]], contains: List[str]
) -> bool:
    if not contains:
        return True
    corpus = "\n".join((n.get("content") or "") for n in notes_uniform).lower()
    return any(str(s).lower() in corpus for s in contains)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Evaluate retrieval quality on a tiny hand-made eval set."
    )
    ap.add_argument("--notes", default="data/notes.json", help="Path to notes JSON")
    ap.add_argument(
        "--eval", dest="eval_path", default="eval/eval.json", help="Path to eval JSON"
    )
    ap.add_argument("--mode", choices=["dense", "bm25", "hybrid"], default="hybrid")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--bm25-weight", type=float, default=0.35)
    ap.add_argument("--min-sim", type=float, default=0.0)
    ap.add_argument(
        "--fast", action="store_true", help="Alias for --mode bm25 (no model download)."
    )
    ap.add_argument(
        "--show-misses", action="store_true", help="Print top results for failed cases."
    )
    args = ap.parse_args()

    notes_raw = load_json(Path(args.notes))
    eval_cases = load_json(Path(args.eval_path))

    if not isinstance(notes_raw, list):
        raise ValueError("notes.json must be a JSON list of notes.")

    notes = to_uniform_notes(notes_raw)
    mode = "bm25" if args.fast else args.mode

    print(f"Loaded notes: {len(notes)} | Eval cases: {len(eval_cases)} | Mode: {mode}")

    # Pre-build indexes depending on mode
    note_embs: Optional[Any] = None
    bm25_index: Optional[Any] = None

    if mode in {"dense", "hybrid"}:
        # NOTE: this may download the model on first run
        note_embs = compute_embeddings(notes)

    if mode in {"bm25", "hybrid"}:
        bm25_index = build_bm25_index(notes)

    hits = 0
    mrr_total = 0.0
    warn_count = 0

    for case in eval_cases:
        q = case.get("query", "")
        contains = case.get("expected_text_contains") or []

        # Helpful warning: if your expected strings aren't even in your notes,
        # Recall@K will always be 0 for this case.
        if contains and not expected_strings_exist_in_corpus(notes, contains):
            warn_count += 1
            print(
                f"[WARN] Expected text not found in corpus for query: {q!r} | expected_text_contains={contains}"
            )

        results = search_notes(
            query=str(q),
            notes=notes,
            note_embs=note_embs,
            bm25_index=bm25_index,
            mode=mode,
            bm25_weight=float(args.bm25_weight),
            top_k=int(args.k),
            min_similarity=float(args.min_sim),
            category=None,
            required_tags=None,
        )

        if case_hit(results, case):
            hits += 1
            for i, r in enumerate(results, start=1):
                if case_hit([r], case):
                    mrr_total += 1.0 / i
                    break
        elif args.show_misses:
            print(f"\n[MISS] query={q!r}")
            for r in results[: min(3, len(results))]:
                note = r.get("note", {}) or {}
                print(
                    f"  score={r.get('score', 0):.3f}  dense={r.get('similarity', 0):.3f}  bm25={r.get('bm25', 0):.2f}  "
                    f"cat={note.get('category','')!r}  preview={str(note.get('content',''))[:80]!r}"
                )

    n = max(1, len(eval_cases))
    print(
        f"Mode: {mode} | K={args.k} | Recall@K={hits / n:.3f} | MRR={mrr_total / n:.3f} | Cases={n} | Warnings={warn_count}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
