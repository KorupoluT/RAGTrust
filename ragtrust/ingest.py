from pathlib import Path
from pypdf import PdfReader

def load_documents(folder: Path):
    """Load .txt and .pdf files. Each result keeps a stable source filename."""
    documents = []
    for path in sorted(folder.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        try:
            if suffix == ".txt":
                text = path.read_text(encoding="utf-8", errors="ignore")
                if text.strip():
                    documents.append({"source": path.name, "text": text})
            elif suffix == ".pdf":
                reader = PdfReader(str(path))
                for page_no, page in enumerate(reader.pages, start=1):
                    page_text = page.extract_text() or ""
                    if page_text.strip():
                        documents.append({
                            "source": path.name,
                            "page": page_no,
                            "text": page_text
                        })
        except Exception as exc:
            print(f"Skipping {path.name}: {exc}")
    return documents

def chunk_documents(documents, chunk_size=500, overlap=80):
    """Split text into word-based chunks while preserving source/page metadata."""
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > overlap >= 0.")
    chunks = []
    step = chunk_size - overlap
    for doc in documents:
        words = doc["text"].split()
        for start in range(0, len(words), step):
            piece = " ".join(words[start:start + chunk_size]).strip()
            if piece:
                chunks.append({
                    "text": piece,
                    "source": doc["source"],
                    "page": doc.get("page"),
                    "chunk_index": len(chunks)
                })
            if start + chunk_size >= len(words):
                break
    return chunks
