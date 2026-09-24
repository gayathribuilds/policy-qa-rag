"""
Step 5: Full RAG Pipeline
=========================
A single function `answer_question()` that:
  1. Retrieves top-k relevant chunks from the vector store
  2. Builds a prompt with the context + user question
  3. Calls the LLM to generate an answer
  4. Returns the answer AND the source documents used

This is the clean single entry point that the Streamlit app calls.
Interview talking point: "Here's the whole RAG loop in one function:
retrieve → build prompt → generate → return answer with sources."
"""

import os
import sys

# Add project root to path so imports work when run from any directory
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from src.retrieve import retrieve_chunks
from src.generate import generate_answer
from typing import Dict, List


def answer_question(
    question: str,
    top_k: int = 3,
    persist_directory: str = "vector_store",
) -> Dict:
    """
    The main RAG pipeline entry point.
    
    Args:
        question: The employee's plain-English question
        top_k: Number of chunks to retrieve (default: 3)
        persist_directory: Where the vector store is saved
    
    Returns:
        Dict with keys:
        - 'answer': the generated answer (str)
        - 'sources': list of source document names (List[str])
        - 'retrieved_chunks': the raw chunks used (List[Dict])
    """
    print("\n" + "=" * 50)
    print(f"RAG PIPELINE: Answering question")
    print(f"Q: {question}")
    print("=" * 50)
    
    # Step A: Retrieve the most relevant chunks from the vector store
    # This uses cosine similarity to find chunks semantically similar to the question
    retrieved_chunks = retrieve_chunks(
        question=question,
        top_k=top_k,
        persist_directory=persist_directory,
    )
    
    # Step B: Generate an answer using the LLM
    # The LLM receives the retrieved chunks as context and is instructed
    # to answer ONLY from that context — preventing hallucination
    answer = generate_answer(question, retrieved_chunks)
    
    # Step C: Extract unique source document names for citation
    sources = list(set(
        chunk["metadata"]["source"] for chunk in retrieved_chunks
    ))
    
    print(f"\n  Answer: {answer[:200]}{'...' if len(answer) > 200 else ''}")
    print(f"  Sources: {sources}")
    print("=" * 50)
    
    return {
        "answer": answer,
        "sources": sources,
        "retrieved_chunks": retrieved_chunks,
    }


# Allow running this file directly for testing
if __name__ == "__main__":
    result = answer_question("How many annual leave days do I get per year?")
    print(f"\nFinal Answer:\n{result['answer']}")
    print(f"\nSources: {result['sources']}")
