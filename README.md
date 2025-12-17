# Smart Notes — Semantic Search (SBERT) + Streamlit

[![CI](https://github.com/RealTimGFM/SmartNoteSystem/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/RealTimGFM/SmartNoteSystem/actions/workflows/ci.yml)
[![Wake Streamlit App](https://github.com/RealTimGFM/SmartNoteSystem/actions/workflows/uptime.yml/badge.svg)](https://github.com/RealTimGFM/SmartNoteSystem/actions/workflows/uptime.yml)
[![Live App](https://img.shields.io/badge/Streamlit-Live%20App-brightgreen?logo=streamlit)](https://smartnote.streamlit.app)

Search your notes by **meaning**, not just keywords. Notes are embedded with Sentence‑BERT (`all-MiniLM-L6-v2`) and ranked using three modes:

- **Dense (AI meaning search)**
- **BM25 (keyword search)**
- **Hybrid (mix of both)**

Live app: https://smartnote.streamlit.app

---

## What each Search Mode does (simple explanation)

### 1) Dense (AI meaning search)
**What it does**
- Turns your notes and your query into “meaning vectors” (**embeddings**).
- Finds notes that are **similar in meaning**, even if the exact words are different.

**Simple example**
- Note: “I’m good at database design and indexing”
- Query: “what are my skills”
- Dense can still match because the meaning is close.

**When to use**
- When you remember the idea but not the exact words.

---

### 2) BM25 (keyword search)
**What it does**
- Works like a classic search engine.
- Finds notes that share **the same keywords** as your query.

**Simple example**
- Query includes “pandas” → BM25 strongly prefers notes containing “pandas”.

**When to use**
- When you know the exact word/name/term you want (library names, error messages, code terms).

---

### 3) Hybrid (mix of meaning + keywords)
**What it does**
- Runs **Dense + BM25** and blends the scores.
- `BM25 weight` controls the mix:
  - Higher weight → more keyword-focused
  - Lower weight → more meaning-focused

**When to use**
- Most of the time. It usually feels best because it handles both:
  - paraphrases (Dense strength)
  - exact words (BM25 strength)

---

## What this app does (important)

This is **retrieval**, not ChatGPT-style Q&A.

If you add a note containing:

> “Alexander III of Macedon … most commonly known as Alexander the Great …”

…and you search: **“what is the full name of alexander”**, the app will return the **best matching note(s)** (likely the Alexander note).  
It does **not** automatically extract one final answer unless you add an extra “answer extraction” step.

---

## Features

### Search
- Dense / BM25 / Hybrid retrieval
- Filters:
  - Category
  - Required tags
  - Minimum similarity (Dense/Hybrid)
  - Top‑K results

### Notes management
- Add notes (content + category + tags)
- Chunk long notes into smaller notes (often improves search)
- Import / export `notes.json`
- Edit notes in a table (`st.data_editor`) and apply changes
- (Optional) Save/load embeddings locally

### Upload documents
Upload common “text extractable” formats and store them as notes:
- Text-like: `txt`, `md`, `csv`, `json`, `log`, `py`, `sql`, `yaml/yml`
- Docs: `pdf`, `docx`, `rtf`
- Optional auto-chunking for long files

---

## Run locally

> Entry point is `app.py`. Run it with Streamlit (not plain `python`).

```bash
git clone https://github.com/RealTimGFM/SmartNoteSystem.git
cd SmartNoteSystem

python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

Local URL: http://localhost:8501

---

## Evaluate retrieval quality

```bash
python scripts/eval_retrieval.py --mode hybrid --bm25-weight 0.35 --k 5 --show-misses
python scripts/eval_retrieval.py --fast --k 5 --show-misses   # BM25 only (no model download)
```

---

## DevOps (GitHub Actions)

### CI (`.github/workflows/ci.yml`)
Runs on pushes + PRs:
- installs dependencies
- lints with **ruff**
- runs tests with **pytest**

### Wake Streamlit App (`.github/workflows/uptime.yml`)
Streamlit Community Cloud apps can sleep when idle. This repo includes a **manual** wake workflow (no cron / no background pings).

How to use:
1. GitHub → Actions
2. Wake Streamlit App
3. Run workflow (URL defaults to https://smartnote.streamlit.app)

---

## License

MIT
