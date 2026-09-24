"""
Step 3: Retrieval
=================
Given a user question, embed it using the SAME embedding model used for
documents, then perform a cosine similarity search against the vector store
to find the most relevant chunks.

Interview note: Why use the same embedding model for queries and documents?
Because embeddings are only meaningful when compared within the same vector
space. If you embed documents with model A and queries with model B, the
vectors are incompatible — cosine similarity would produce meaningless results.
Both must use the same model so that the geometric relationships
(e.g., closeness in vector space) accurately reflect semantic similarity.
"""

import chromadb
from sentence_transformers import SentenceTransformer
from typing import List, Dict


# Use the same embedding model as in embed_and_store.py
# (same vector space — this is essential for valid comparisons)
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"


def retrieve_chunks(
    question: str,
    top_k: int = 3,
    persist_directory: str = "vector_store",
    collection_name: str = "policy_chunks",
) -> List[Dict]:
    """
    Retrieve the top-k most relevant chunks for a given question.
    
    Returns a list of dicts with keys:
    - 'text': the chunk content
    - 'score': similarity score (higher = more relevant)
    - 'metadata': source filename + chunk index
    """
    print(f"  Querying: \"{question[:80]}{'...' if len(question) > 80 else ''}\"")
    
    # Load the same embedding model used during indexing
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    
    # Connect to the persisted ChromaDB
    client = chromadb.PersistentClient(path=persist_directory)
    collection = client.get_collection(name=collection_name)
    
    # Embed the query using the SAME model as the documents
    # This ensures query and document vectors are in the same space
    query_embedding = model.encode([question])
    
    # Perform similarity search in ChromaDB
    # ChromaDB uses cosine similarity by default
    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=top_k,
    )
    
    # Format results into a clean list
    retrieved_chunks = []
    for i in range(len(results["ids"][0])):
        retrieved_chunks.append({
            "text": results["documents"][0][i],
            "score": 1 - results["distances"][0][i],  # Convert distance to similarity
            "metadata": results["metadatas"][0][i],
        })
    
    # Print retrieved chunks for debugging/demo purposes
    print(f"\n  Retrieved {len(retrieved_chunks)} chunks:")
    for idx, chunk in enumerate(retrieved_chunks):
        print(f"    Chunk {idx + 1}:")
        print(f"      Source: {chunk['metadata']['source']}")
        print(f"      Score: {chunk['score']:.4f}")
        print(f"      Text preview: {chunk['text'][:120]}...")
    
    return retrieved_chunks


# Allow running this file directly for testing
if __name__ == "__main__":
    test_question = "How many leave days do I get per year?"
    results = retrieve_chunks(test_question)
    print("\nRetrieved results:")
    for r in results:
        print(f"  [{r['score']:.3f}] {r['metadata']['source']}: {r['text'][:100]}...")
