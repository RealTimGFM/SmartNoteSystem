from __future__ import annotations

from pathlib import Path

TEXT_EXTS = {
    ".txt",
    ".md",
    ".rst",
    ".log",
    ".csv",
    ".tsv",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".ini",
    ".cfg",
    ".py",
    ".ipynb",
    ".sql",
    ".sh",
    ".bat",
    ".ps1",
    ".js",
    ".ts",
    ".jsx",
    ".tsx",
    ".java",
    ".cs",
    ".go",
    ".rs",
    ".rb",
    ".php",
    ".html",
    ".htm",
    ".xml",
}

DOCX_EXTS = {".docx"}
PDF_EXTS = {".pdf"}
RTF_EXTS = {".rtf"}


def _read_text_file(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return path.read_text(encoding="cp1252", errors="replace")


def _looks_like_text(s: str) -> bool:
    if not s:
        return False
    printable = sum((ch.isprintable() or ch in "\n\t\r") for ch in s)
    return (printable / max(1, len(s))) > 0.85


def extract_text(file_path: str) -> str:
    """
    Extract text from a file path. Supports:
      - Many plaintext/code formats
      - .docx (python-docx)
      - .pdf (pdfplumber)
      - .rtf (striprtf)

    Unknown extensions: we try decoding as text; if it looks like text, we accept it.
    """
    path = Path(file_path)
    ext = path.suffix.lower()

    if ext in TEXT_EXTS:
        return _read_text_file(path)

    if ext in DOCX_EXTS:
        from docx import Document  # type: ignore

        doc = Document(str(path))
        return "\n".join(p.text for p in doc.paragraphs).strip()

    if ext in PDF_EXTS:
        import pdfplumber  # type: ignore

        parts = []
        with pdfplumber.open(str(path)) as pdf:
            for page in pdf.pages:
                txt = page.extract_text() or ""
                if txt.strip():
                    parts.append(txt)
        return "\n\n".join(parts).strip()

    if ext in RTF_EXTS:
        from striprtf.striprtf import rtf_to_text  # type: ignore

        return rtf_to_text(path.read_text(encoding="utf-8", errors="ignore")).strip()

    # Fallback: treat unknown files as text if decodable & mostly printable.
    raw = path.read_text(encoding="utf-8", errors="ignore")
    if _looks_like_text(raw):
        return raw.strip()

    raise ValueError(
        f"Unsupported file type: {ext}. Try exporting to .txt or .pdf first."
    )
