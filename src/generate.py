"""
Step 4: Generation
==================
Takes the retrieved chunks and user question, constructs a clear prompt,
and calls an LLM to generate an answer.

Interview note: Why instruct the LLM to "only use the provided context"?
This is the core value proposition of RAG vs. a plain chatbot. Without this
instruction, the LLM might hallucinate — confidently make up an answer that
sounds correct but isn't grounded in any real document. By constraining the
LLM to only use the provided context, we ensure answers are traceable to
actual company documents. If the context doesn't contain the answer, the
LLM should say "I don't know" rather than fabricate a response. This makes
the system reliable enough for employee-facing use.
"""

import os
import sys

# Add project root to path so imports work when run from any directory
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from dotenv import load_dotenv
from typing import List, Dict


def build_prompt(question: str, retrieved_chunks: List[Dict]) -> str:
    """
    Construct the prompt for the LLM.
    
    The prompt includes:
    1. A system instruction that defines the LLM's role
    2. The retrieved context (from company documents)
    3. The user's question
    
    The "answer only from context" instruction prevents hallucination —
    this is what makes RAG trustworthy compared to a plain chatbot.
    """
    # Format the retrieved chunks into a numbered context block
    context_parts = []
    for idx, chunk in enumerate(retrieved_chunks, 1):
        source = chunk["metadata"]["source"]
        context_parts.append(f"[Source {idx}: {source}]\n{chunk['text']}")
    
    context_text = "\n\n---\n\n".join(context_parts)
    
    # Build the full prompt with clear instructions
    prompt = f"""You are a helpful company policy assistant. Answer employee questions accurately using ONLY the information provided in the context below.

CRITICAL INSTRUCTIONS:
- Answer ONLY using the provided context. Do not use any outside knowledge.
- If the answer is not in the context, say "I don't have that information in the available documents." Do NOT make up an answer.
- Be concise and direct. Give the specific answer the employee needs.
- If multiple parts of the context are relevant, synthesize them into a clear answer.

CONTEXT (from company policy documents):
{context_text}

EMPLOYEE QUESTION: {question}

ANSWER:"""
    
    return prompt


def generate_answer(question: str, retrieved_chunks: List[Dict]) -> str:
    """
    Generate an answer using the Gemini API (or any OpenAI-compatible API).
    Falls back to a simple local generation if no API key is configured.
    
    This function loads the API key from .env (never hardcoded).
    """
    # Load environment variables from .env file
    load_dotenv()
    
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("OPENAI_API_KEY")
    api_provider = os.getenv("API_PROVIDER", "gemini")  # "gemini" or "openai"
    
    prompt = build_prompt(question, retrieved_chunks)
    
    # Use Gemini API if configured
    if api_key and api_provider == "gemini":
        return _call_gemini_api(prompt, api_key)
    # Use OpenAI-compatible API if configured
    elif api_key and api_provider == "openai":
        return _call_openai_api(prompt, api_key)
    else:
        # Fallback: return the context itself as the answer
        # This lets the pipeline work without any API key for testing
        return _fallback_answer(retrieved_chunks)


def _call_gemini_api(prompt: str, api_key: str) -> str:
    """Call the Google Gemini API for generation."""
    import requests
    
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={api_key}"
    
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.3,  # Low temperature = more factual, less creative
            "maxOutputTokens": 500,
        }
    }
    
    response = requests.post(url, json=payload, timeout=30)
    response.raise_for_status()
    
    result = response.json()
    answer = result["candidates"][0]["content"]["parts"][0]["text"]
    return answer.strip()


def _call_openai_api(prompt: str, api_key: str) -> str:
    """Call an OpenAI-compatible API for generation."""
    import requests
    
    api_base = os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1")
    
    url = f"{api_base}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": os.getenv("LLM_MODEL", "gpt-3.5-turbo"),
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.3,
        "max_tokens": 500,
    }
    
    response = requests.post(url, headers=headers, json=payload, timeout=30)
    response.raise_for_status()
    
    result = response.json()
    answer = result["choices"][0]["message"]["content"]
    return answer.strip()


def _fallback_answer(retrieved_chunks: List[Dict]) -> str:
    """
    Fallback when no LLM API is configured.
    Returns the most relevant chunk as the answer.
    This lets the pipeline work end-to-end for testing.
    """
    if not retrieved_chunks:
        return "No relevant information found in the company documents."
    
    # Use the highest-scoring chunk as the answer
    best_chunk = retrieved_chunks[0]
    source = best_chunk["metadata"]["source"]
    
    return (
        f"[No LLM API configured — showing raw retrieval result]\n\n"
        f"{best_chunk['text']}\n\n"
        f"(Source: {source})"
    )


# Allow running this file directly for testing
if __name__ == "__main__":
    # Test with a mock chunk
    mock_chunks = [
        {
            "text": "All employees are entitled to 20 days of paid annual leave.",
            "score": 0.85,
            "metadata": {"source": "leave_policy.txt", "chunk_index": 0},
        }
    ]
    answer = generate_answer("How many leave days do I get?", mock_chunks)
    print(f"Answer: {answer}")
