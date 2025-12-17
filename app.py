import json
import hashlib
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from smartnotes.chunking import chunk_note
from smartnotes.search import (
    build_bm25_index,
    compute_embeddings,
    search_notes,
    to_uniform_notes,
)
from smartnotes.storage import load_notes, save_notes
from smartnotes.extract import extract_text

DATA_PATH = Path(__file__).resolve().parent / "data" / "notes.json"
EMB_PATH = Path(__file__).resolve().parent / "models" / "note_embeddings.npy"
EMB_HASH_PATH = Path(__file__).resolve().parent / "models" / "note_embeddings.hash"

st.set_page_config(page_title="Smart Notes (Semantic Search)", layout="wide")
st.title("🗒️ Smart Notes — Semantic Search (SBERT)")
st.caption("Search by meaning, not keywords. Model: all-MiniLM-L6-v2")


def _stretch_kwargs(fn):
    """Compatibility wrapper for Streamlit's ongoing width API changes."""
    try:
        params = inspect.signature(fn).parameters
    except Exception:
        return {}

    if "width" in params:
        return {"width": "stretch"}
    if "use_container_width" in params:
        return {"use_container_width": True}
    return {}


BTN_STRETCH = _stretch_kwargs(st.button)
DL_STRETCH = _stretch_kwargs(st.download_button)


def parse_tags_csv(s: str) -> list[str]:
    return [t.strip() for t in (s or "").split(",") if t.strip()]


def notes_hash(notes_uniform: list[dict]) -> str:
    payload = json.dumps(notes_uniform, sort_keys=True, ensure_ascii=False).encode(
        "utf-8"
    )
    return hashlib.sha256(payload).hexdigest()


def invalidate_indices():
    """Call whenever notes change."""
    st.session_state.last_hash = ""
    st.session_state.note_embs = None
    st.session_state.bm25_index = None
    st.session_state.loaded_embs = False


# -----------------------
# Session state init
# -----------------------
if "notes" not in st.session_state:
    try:
        st.session_state.notes = load_notes(DATA_PATH)
    except Exception:
        st.session_state.notes = []

if "note_embs" not in st.session_state:
    st.session_state.note_embs = None

if "bm25_index" not in st.session_state:
    st.session_state.bm25_index = None

if "last_hash" not in st.session_state:
    st.session_state.last_hash = ""

if "loaded_embs" not in st.session_state:
    st.session_state.loaded_embs = False


# -----------------------
# Sidebar: Notes Manager
# -----------------------
with st.sidebar:
    st.header("Notes Manager")
    st.info(
        "Your notes live in memory until you **Save notes**. Export anytime as JSON."
    )

    with st.expander("➕ Add a Note", expanded=True):
        new_content = st.text_area(
            "Note content", height=120, placeholder="Write a note…"
        )
        new_cat = st.text_input("Category", value="General")
        new_tags = st.text_input("Tags (comma-separated)", value="")

        if st.button("Add note", type="primary", **BTN_STRETCH):
            if new_content.strip():
                st.session_state.notes.append(
                    {
                        "content": new_content.strip(),
                        "category": (new_cat.strip() or "General"),
                        "tags": parse_tags_csv(new_tags),
                    }
                )
                invalidate_indices()
                st.success("Added.")
            else:
                st.warning("Please write something first.")

    with st.expander("🪓 Chunk a Long Note", expanded=False):
        chunk_text = st.text_area("Paste long note to chunk", height=120)
        max_words = st.slider("Max words per chunk", 50, 300, 120, 10)
        chunk_cat = st.text_input("Category for chunks", value="Chunked")
        chunk_tags = st.text_input("Tags for chunks (comma-separated)", value="chunked")

        if st.button("Chunk into multiple notes", **BTN_STRETCH):
            if chunk_text.strip():
                chunks = chunk_note(chunk_text.strip(), max_words=max_words)
                for i, c in enumerate(chunks, start=1):
                    st.session_state.notes.append(
                        {
                            "content": f"[Chunk {i}/{len(chunks)}]\n\n{c}",
                            "category": (chunk_cat.strip() or "Chunked"),
                            "tags": parse_tags_csv(chunk_tags),
                        }
                    )
                invalidate_indices()
                st.success(f"Created {len(chunks)} notes.")
            else:
                st.warning("Please paste a note to chunk.")

    with st.expander("⬆️ Upload Documents (anything text-like)", expanded=False):
        st.caption(
            "Upload files — we extract text when possible (txt/docx/pdf/rtf + many text formats)."
        )

        # Let user upload anything. Extraction will decide what is supported.
        up_files = st.file_uploader(
            "Upload files",
            type=None,
            accept_multiple_files=True,
        )

        up_cat = st.text_input("Category for uploaded notes", value="Uploaded")
        up_tags = st.text_input(
            "Tags for uploaded notes (comma-separated)", value="upload"
        )

        auto_chunk = st.checkbox("Auto-chunk long documents", value=True)
        up_max_words = st.slider(
            "Chunk size (max words)", 50, 400, 120, 10, disabled=not auto_chunk
        )

        if st.button("Add uploaded files as notes", type="primary", **BTN_STRETCH):
            if not up_files:
                st.warning("Please upload one or more files first.")
            else:
                added = 0
                for f in up_files:
                    raw = f.getvalue()
                    text, warns = extract_text(f.name, raw)

                    for w in warns:
                        st.warning(w)

                    if not (text or "").strip():
                        continue

                    base = f"Source: {f.name}\n\n{text.strip()}"
                    tags = parse_tags_csv(up_tags)

                    if auto_chunk:
                        chunks = chunk_note(base, max_words=up_max_words)
                        if len(chunks) > 1:
                            for i, c in enumerate(chunks, start=1):
                                st.session_state.notes.append(
                                    {
                                        "content": f"[{f.name} — chunk {i}/{len(chunks)}]\n\n{c}",
                                        "category": (up_cat.strip() or "Uploaded"),
                                        "tags": tags,
                                    }
                                )
                            added += len(chunks)
                            continue

                    st.session_state.notes.append(
                        {
                            "content": base,
                            "category": (up_cat.strip() or "Uploaded"),
                            "tags": tags,
                        }
                    )
                    added += 1

                invalidate_indices()
                st.success(f"Added {added} note(s) from uploads.")

    with st.expander("📦 Import / Export", expanded=False):
        uploaded = st.file_uploader("Import notes.json", type=["json"])
        if uploaded is not None:
            try:
                incoming = json.load(uploaded)
                if isinstance(incoming, list):
                    st.session_state.notes = incoming
                    invalidate_indices()
                    st.success(f"Imported {len(incoming)} notes.")
                else:
                    st.error("Expected a list of notes in JSON.")
            except Exception as e:
                st.error(f"Failed to import: {e}")

        st.download_button(
            "Download notes.json",
            data=json.dumps(
                st.session_state.notes, ensure_ascii=False, indent=2
            ).encode("utf-8"),
            file_name="notes.json",
            mime="application/json",
            **DL_STRETCH,
        )

    with st.expander("⚙️ Embeddings / Storage", expanded=False):
        if st.button("🔄 Rebuild indexes now", **BTN_STRETCH):
            invalidate_indices()
            st.success("Will rebuild on next search.")

        cols = st.columns(2)

        with cols[0]:
            if st.button("💾 Save notes to disk", **BTN_STRETCH):
                try:
                    save_notes(DATA_PATH, st.session_state.notes)
                    st.success(f"Saved to {DATA_PATH}")
                except Exception as e:
                    st.error(f"Save failed: {e}")

            if st.button("💾 Save embeddings", **BTN_STRETCH):
                if st.session_state.note_embs is None:
                    st.warning(
                        "No embeddings in memory yet. Run a dense/hybrid search first."
                    )
                else:
                    EMB_PATH.parent.mkdir(parents=True, exist_ok=True)
                    np.save(EMB_PATH, st.session_state.note_embs)
                    # Save hash so we can detect staleness later
                    uniform_now = to_uniform_notes(st.session_state.notes)
                    EMB_HASH_PATH.write_text(notes_hash(uniform_now), encoding="utf-8")
                    st.success(f"Saved to {EMB_PATH}")

        with cols[1]:
            if st.button("📥 Load embeddings", **BTN_STRETCH):
                if not EMB_PATH.exists():
                    st.warning("No saved embeddings found.")
                else:
                    try:
                        embs = np.load(EMB_PATH)
                        uniform_now = to_uniform_notes(st.session_state.notes)
                        current_h = notes_hash(uniform_now)

                        if EMB_HASH_PATH.exists():
                            saved_h = EMB_HASH_PATH.read_text(encoding="utf-8").strip()
                            if saved_h != current_h:
                                st.warning(
                                    "Saved embeddings do not match current notes. Rebuild embeddings."
                                )
                                st.session_state.note_embs = None
                                st.session_state.loaded_embs = False
                            else:
                                st.session_state.note_embs = embs
                                st.session_state.loaded_embs = True
                                st.session_state.last_hash = current_h
                                st.success("Loaded embeddings from disk.")
                        else:
                            st.warning(
                                "Loaded embeddings, but no hash file found. They may be stale."
                            )
                            st.session_state.note_embs = embs
                            st.session_state.loaded_embs = True
                    except Exception as e:
                        st.error(f"Load failed: {e}")

    with st.expander("🧹 Cleanup", expanded=False):
        if st.button("Clear all notes (in memory)", **BTN_STRETCH):
            st.session_state.notes = []
            invalidate_indices()
            st.success("Cleared.")


# -----------------------
# Prepare derived data
# -----------------------
notes = st.session_state.notes
uniform = to_uniform_notes(notes)
cats = sorted(set(n.get("category", "General") for n in uniform))
tag_pool = sorted({t for n in uniform for t in (n.get("tags", []) or [])})


# -----------------------
# Main UI
# -----------------------
left, right = st.columns([2, 1])

with left:
    st.header("Search")
    query = st.text_input(
        "Type a question or concept", placeholder="e.g., 'what are my skills'"
    )
    top_k = st.slider("Top K results", 1, 20, 5)
    min_sim = st.slider("Minimum similarity (dense/hybrid)", 0.0, 1.0, 0.0, 0.01)
    search_mode = st.selectbox("Search mode", ["hybrid", "dense", "bm25"], index=0)
    bm25_weight = st.slider("BM25 weight (hybrid only)", 0.0, 1.0, 0.35, 0.05)

with right:
    st.header("Filters")
    selected_cat = st.selectbox("Category", options=["(any)"] + cats)
    required_tags_ui = st.multiselect("Required tags (AND)", options=tag_pool)
    extra_tags_csv = st.text_input("Extra required tags (comma-separated)", value="")

# -----------------------
# Search execution (DBE)
# -----------------------
if query and query.strip():
    category_param = None if selected_cat == "(any)" else selected_cat
    required_tags = (
        list(required_tags_ui) + parse_tags_csv(extra_tags_csv)
        if (required_tags_ui or extra_tags_csv)
        else None
    )

    need_dense = search_mode in ("dense", "hybrid")
    need_bm25 = search_mode in ("bm25", "hybrid")

    # Compute hash (used to detect note changes vs cached embeddings/index)
    current_h = notes_hash(uniform)

    # Dense embeddings: build only when needed, only when stale/missing
    if need_dense and (
        st.session_state.note_embs is None or st.session_state.last_hash != current_h
    ):
        with st.spinner("Encoding notes (downloads model on first run)..."):
            st.session_state.note_embs = compute_embeddings(uniform)
            st.session_state.last_hash = current_h

    # BM25 index: build only when needed, rebuild when notes change
    if need_bm25 and (
        st.session_state.bm25_index is None or st.session_state.last_hash != current_h
    ):
        st.session_state.bm25_index = build_bm25_index(uniform)

    results = search_notes(
        query=query.strip(),
        notes=uniform,
        note_embs=st.session_state.note_embs,
        bm25_index=st.session_state.bm25_index,
        mode=search_mode,
        bm25_weight=bm25_weight,
        top_k=top_k,
        min_similarity=min_sim,
        category=category_param,
        required_tags=required_tags,
    )

    st.subheader("Results")
    if not results:
        st.info("No matches. Try lowering Minimum similarity or adding more notes.")
    else:
        st.caption(f"Found {len(results)} result(s).")
        for r in results:
            note = r.get("note", {})
            score = float(r.get("score", 0.0))
            sim = float(r.get("similarity", 0.0))
            bm25 = float(r.get("bm25", 0.0))

            if search_mode == "hybrid":
                st.markdown(
                    f"**Score:** {score:.3f} | **Dense:** {sim:.3f} | **BM25:** {bm25:.2f}"
                )
            elif search_mode == "dense":
                st.markdown(f"**Dense similarity:** {sim:.3f}")
            else:
                st.markdown(f"**BM25:** {bm25:.2f}")

            content = note.get("content", "")
            st.write(content[:900] + ("..." if len(content) > 900 else ""))
            st.caption(
                f"Category: {note.get('category','')} | Tags: {note.get('tags', [])}"
            )
            st.divider()
else:
    st.info("Type a query to search your notes.")


# -----------------------
# Edit notes table
# -----------------------
st.subheader("Edit notes (table)")
editor_df = pd.DataFrame(uniform)
if not editor_df.empty:
    editor_df["tags"] = editor_df["tags"].apply(
        lambda x: ", ".join(x) if isinstance(x, list) else ""
    )

edited_df = st.data_editor(
    editor_df,
    num_rows="dynamic",
    hide_index=True,
    **_stretch_kwargs(st.data_editor),
    height=350,
)

c1, c2 = st.columns(2)

with c1:
    if st.button("✅ Apply edits", type="primary", **BTN_STRETCH):
        new_notes = []
        for _, row in edited_df.iterrows():
            content = str(row.get("content", "")).strip()
            if not content:
                continue
            new_notes.append(
                {
                    "content": content,
                    "category": str(row.get("category", "General")).strip()
                    or "General",
                    "tags": parse_tags_csv(str(row.get("tags", ""))),
                }
            )

        st.session_state.notes = new_notes
        invalidate_indices()
        st.success("Edits applied.")

with c2:
    st.download_button(
        "📤 Download edited notes.json",
        data=json.dumps(st.session_state.notes, ensure_ascii=False, indent=2).encode(
            "utf-8"
        ),
        file_name="notes.json",
        mime="application/json",
        **DL_STRETCH,
    )
