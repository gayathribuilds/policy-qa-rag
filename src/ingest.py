"""
Step 1: Ingest & Chunk
======================
Loads all documents from data/raw_docs/ (supports .txt and .pdf),
cleans the text, splits each document into overlapping chunks,
and attaches metadata (source filename + chunk index) to every chunk.

Interview note: Chunking is necessary because embedding models have a
maximum input length (~512 tokens for all-MiniLM-L6-v2). We split
documents into smaller pieces so each one fits within that limit.
"""

import os
import re
from pathlib import Path
from typing import List, Dict


def load_documents(data_dir: str) -> List[Dict]:
    """
    Load all .txt and .pdf files from the given directory.
    Returns a list of dicts with keys: 'content' (str), 'source' (filename).
    
    PDF support is included but optional — if PyPDF2 is not installed,
    PDF files are skipped gracefully.
    """
    documents = []
    data_path = Path(data_dir)
    
    if not data_path.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")
    
    for file_path in sorted(data_path.iterdir()):
        if file_path.suffix.lower() == ".txt":
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
            documents.append({"content": content, "source": file_path.name})
            
        elif file_path.suffix.lower() == ".pdf":
            try:
                import PyPDF2
                reader = PyPDF2.PdfReader(str(file_path))
                content = ""
                for page in reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        content += page_text + "\n"
                documents.append({"content": content, "source": file_path.name})
            except ImportError:
                print(f"  [SKIP] PyPDF2 not installed — skipping PDF: {file_path.name}")
                continue
    
    print(f"  Loaded {len(documents)} document(s) from {data_dir}")
    return documents


def clean_text(text: str) -> str:
    """
    Basic text cleaning: collapse multiple whitespace, strip trailing spaces,
    and remove page headers/footers (common PDF artifacts).
    """
    # Remove common PDF artifacts like repeated page numbers or headers
    text = re.sub(r'\n{3,}', '\n\n', text)   # collapse 3+ newlines to 2
    text = re.sub(r'[ \t]+', ' ', text)        # collapse multiple spaces/tabs
    text = text.strip()
    return text


def chunk_text(
    text: str,
    chunk_size: int = 400,
    chunk_overlap: int = 50,
) -> List[str]:
    """
    Split text into chunks of approximately `chunk_size` characters,
    with `chunk_overlap` characters of overlap between consecutive chunks.
    
    WHY OVERLAP MATTERS (common interview question):
    Without overlap, a sentence or paragraph that happens to fall exactly
    at a chunk boundary would be split across two chunks — and neither
    chunk would contain the full answer. Overlapping by ~50 characters
    ensures that content near boundaries appears in at least one chunk
    in its entirety, reducing the chance that a relevant answer is lost.
    """
    chunks = []
    start = 0
    
    while start < len(text):
        # Find a natural break point: try to end at a sentence or paragraph
        end = start + chunk_size
        
        # If we're not at the end of text, try to break at a sentence boundary
        if end < len(text):
            # Look for the last sentence-ending punctuation within the chunk
            for sep in ["\n\n", "\n", ". ", "! ", "? "]:
                last_sep = text.rfind(sep, start + chunk_size // 2, end)
                if last_sep != -1:
                    end = last_sep + len(sep)
                    break
        
        chunk = text[start:end].strip()
        if chunk:  # Only add non-empty chunks
            chunks.append(chunk)
        
        # Move start forward, but overlap by chunk_overlap characters
        # so content near the boundary appears in both chunks
        start = end - chunk_overlap if end < len(text) else len(text)
    
    return chunks


def ingest_and_chunk(
    data_dir: str = "data/raw_docs",
    chunk_size: int = 400,
    chunk_overlap: int = 50,
) -> List[Dict]:
    """
    Main ingestion function: load docs → clean → chunk → attach metadata.
    Returns a list of chunk dicts with keys: 'text', 'metadata'.
    """
    print("=" * 50)
    print("STEP 1: Ingesting & Chunking Documents")
    print("=" * 50)
    
    # Step 1a: Load all documents
    documents = load_documents(data_dir)
    
    all_chunks = []
    
    for doc in documents:
        # Step 1b: Clean the raw text
        cleaned = clean_text(doc["content"])
        
        # Step 1c: Split into overlapping chunks
        text_chunks = chunk_text(cleaned, chunk_size, chunk_overlap)
        
        # Step 1d: Attach metadata (source filename + chunk index)
        for idx, chunk in enumerate(text_chunks):
            all_chunks.append({
                "text": chunk,
                "metadata": {
                    "source": doc["source"],
                    "chunk_index": idx,
                },
            })
    
    # Sanity check: print chunking statistics
    if all_chunks:
        avg_length = sum(len(c["text"]) for c in all_chunks) / len(all_chunks)
        print(f"  Total chunks created: {len(all_chunks)}")
        print(f"  Average chunk length: {avg_length:.0f} characters")
        print(f"  Chunk size target: {chunk_size} characters")
        print(f"  Overlap: {chunk_overlap} characters")
    else:
        print("  WARNING: No chunks were created. Check data/raw_docs/ directory.")
    
    print("=" * 50)
    return all_chunks


# Allow running this file directly for testing
if __name__ == "__main__":
    chunks = ingest_and_chunk()
    # Print the first chunk as a sample
    if chunks:
        print("\nSample chunk:")
        print(f"  Source: {chunks[0]['metadata']['source']}")
        print(f"  Chunk index: {chunks[0]['metadata']['chunk_index']}")
        print(f"  Text (first 200 chars): {chunks[0]['text'][:200]}...")
