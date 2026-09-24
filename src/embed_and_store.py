"""
Step 2: Embed & Store
=====================
Uses sentence-transformers with all-MiniLM-L6-v2 to convert each text
chunk into a vector embedding, then stores everything in ChromaDB.

Interview note: What is an embedding?
An embedding is a list of numbers (a vector) that represents the semantic
meaning of a piece of text. The all-MiniLM-L6-v2 model converts text into
a 384-dimensional vector. Texts with similar meanings end up with similar
vectors (close together in vector space), even if they use different words.
This is what makes semantic search possible — searching by meaning, not
just by exact keyword match.
"""

import chromadb
from sentence_transformers import SentenceTransformer
from typing import List, Dict


# The embedding model we use for both documents AND queries.
# Using the SAME model is critical: query and document embeddings must
# live in the same vector space to be comparable via cosine similarity.
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"


def get_embedding_model() -> SentenceTransformer:
    """Load and return the sentence-transformers embedding model."""
    print(f"  Loading embedding model: {EMBEDDING_MODEL_NAME}")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    print(f"  Model loaded. Embedding dimension: {model.get_embedding_dimension()}")
    return model


def embed_and_store(
    chunks: List[Dict],
    persist_directory: str = "vector_store",
    collection_name: str = "policy_chunks",
) -> chromadb.Collection:
    """
    Embed all chunks and store them in a ChromaDB collection.
    
    For each chunk, we store:
    - id: unique identifier (e.g., "leave_policy.txt_chunk_0")
    - embedding: the 384-dim vector from all-MiniLM-L6-v2
    - document: the original text (so we can retrieve it later)
    - metadata: source filename + chunk index (for citation)
    """
    print("=" * 50)
    print("STEP 2: Embedding & Storing in Vector Database")
    print("=" * 50)
    
    if not chunks:
        print("  No chunks to embed. Run ingest.py first.")
        return None
    
    # Load the embedding model
    model = get_embedding_model()
    
    # Create a persistent ChromaDB client (data saved to disk)
    client = chromadb.PersistentClient(path=persist_directory)
    
    # Delete existing collection if it exists, to rebuild fresh
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass  # Collection doesn't exist yet, that's fine
    
    collection = client.create_collection(name=collection_name)
    
    # Prepare data for batch embedding
    chunk_texts = [chunk["text"] for chunk in chunks]
    chunk_ids = [
        f"{chunk['metadata']['source']}_chunk_{chunk['metadata']['chunk_index']}"
        for chunk in chunks
    ]
    chunk_metadatas = [chunk["metadata"] for chunk in chunks]
    
    # Embed all chunk texts at once (batch processing is much faster)
    print(f"  Embedding {len(chunk_texts)} chunks...")
    embeddings = model.encode(chunk_texts, show_progress_bar=True)
    
    # Store embeddings + text + metadata in ChromaDB
    # ChromaDB handles the vector index and persistence automatically
    collection.add(
        ids=chunk_ids,
        embeddings=embeddings.tolist(),
        documents=chunk_texts,
        metadatas=chunk_metadatas,
    )
    
    print(f"  Stored {len(chunk_ids)} chunks in ChromaDB")
    print(f"  Collection: {collection_name}")
    print(f"  Persisted to: {persist_directory}")
    print("=" * 50)
    
    return collection


# Allow running this file directly for testing
if __name__ == "__main__":
    from ingest import ingest_and_chunk
    
    chunks = ingest_and_chunk()
    if chunks:
        embed_and_store(chunks)
