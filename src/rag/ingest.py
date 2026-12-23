"""Ingestion: PDFs in data/raw/<role>/ -> chunks -> embeddings -> Qdrant.

Run:  python src/rag/ingest.py            (uses data/raw)
      python src/rag/ingest.py --data-dir some/other/folder
"""
import argparse #reads options you type after the command, like --data-dir.
import sys
import uuid #makes unique id
from pathlib import Path

import pymupdf
from fastembed import TextEmbedding
from qdrant_client import QdrantClient, models

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config

MIN_TEXT_CHARS = 30  # fewer characters than this on a page => probably a scan


_ocr = None


def ocr_page(page) -> str:
    """Read text from a scanned page: render it as an image, then run OCR."""
    global _ocr
    if _ocr is None:
        from rapidocr import RapidOCR  # loaded only if a scanned page exists
        _ocr = RapidOCR()
    result = _ocr(page.get_pixmap(dpi=200).tobytes("png"))
    return " ".join(result.txts or [])


def read_pdf(path: Path):
    """Yield (page_number, text). Pages with almost no text are scanned images."""
    with pymupdf.open(path) as doc:
        for page_no, page in enumerate(doc, start=1):
            text = page.get_text()
            if len(text.strip()) < MIN_TEXT_CHARS and page.get_images():
                text = ocr_page(page)
            yield page_no, text


def chunk_text(text: str, size: int, overlap: int):
    text = " ".join(text.split())  # collapse whitespace and newlines
    step = size - overlap
    for start in range(0, len(text), step):
        piece = text[start:start + size].strip()
        if piece:
            yield piece


def collect_chunks(data_dir: Path):
    chunks, needs_ocr = [], []
    for pdf in sorted(data_dir.rglob("*.pdf")):
        role = pdf.relative_to(data_dir).parts[0]  # folder name = who may read it
        if role not in config.ROLE_ACCESS:
            print(f"  skip {pdf.name}: folder '{role}' is not a known role")
            continue
        for page_no, text in read_pdf(pdf):
            if len(text.strip()) < MIN_TEXT_CHARS:
                needs_ocr.append((pdf.name, page_no))
                continue
            for piece in chunk_text(text, config.CHUNK_SIZE, config.CHUNK_OVERLAP):
                chunks.append({"file": pdf.name, "page": page_no, "role": role, "text": piece})
    return chunks, needs_ocr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=config.RAW_DIR)
    args = ap.parse_args()

    chunks, needs_ocr = collect_chunks(args.data_dir)
    n_files = len({c["file"] for c in chunks})
    print(f"{n_files} PDFs -> {len(chunks)} chunks")
    if needs_ocr:
        print(f"WARNING: {len(needs_ocr)} pages had no readable text (even after OCR) "
              f"and were skipped. First few: {needs_ocr[:5]}")
    if not chunks:
        print("Nothing to ingest. Put PDFs in data/raw/public, data/raw/hr or data/raw/admin.")
        return

    embedder = TextEmbedding(config.EMBED_MODEL)
    vectors = [v.tolist() for v in embedder.embed([c["text"] for c in chunks])]

    client = QdrantClient(path=str(config.QDRANT_PATH))
    if client.collection_exists(config.COLLECTION):
        client.delete_collection(config.COLLECTION)  # rebuild from scratch each run
    client.create_collection(config.COLLECTION, vectors_config=models.VectorParams(
        size=len(vectors[0]), distance=models.Distance.COSINE))
    client.upsert(config.COLLECTION, points=[
        models.PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{c['file']}|{c['page']}|{i}")),
            vector=vectors[i], payload=c)
        for i, c in enumerate(chunks)
    ])
    print(f"Stored {len(chunks)} chunks in {config.QDRANT_PATH}")


if __name__ == "__main__":
    main()
