# Company Policy Q&A Bot

A small retrieval-augmented generation (RAG) application for asking plain-language questions about sample company policies. A Streamlit chat interface shows each answer together with the source document names.

> **Documents are examples.** The four policy files were created for this demo. They are not policies of a real company and should not be used as employment guidance.

## How it works

```mermaid
flowchart LR
    A[Four sample policy files] --> B[Load, clean and chunk]
    B --> C[all-MiniLM-L6-v2 embeddings]
    C --> D[(Local ChromaDB index)]
    E[Employee question] --> F[Embed question]
    F --> G[Retrieve top matching chunks]
    D --> G
    G --> H{API key configured?}
    H -->|Yes| I[Gemini or OpenAI-compatible API]
    H -->|No| J[Return best source passage]
    I --> K[Answer and source names]
    J --> K
    K --> L[Streamlit chat]
```

`src/ingest.py` reads TXT files (and PDFs when PyPDF2 is installed), cleans the text, and creates roughly 400-character chunks with 50-character overlap. `src/embed_and_store.py` converts those chunks to 384-dimensional embeddings with `all-MiniLM-L6-v2` and persists them in a local ChromaDB collection. `src/retrieve.py` embeds each question with the **same model** and requests the top three matches by default. `src/rag_pipeline.py` passes the matches to `src/generate.py`, which builds a context-only prompt and calls Gemini or an OpenAI-compatible endpoint. With no API key, the app returns the highest-ranked source passage instead of generating an answer.

## Quick start

Use Python 3.10 or newer and run these commands from the repository root:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/embed_and_store.py
streamlit run app/chatbot_ui.py
```

The chat works in passage-return mode without an API key. To enable generated answers, copy `.env.example` to `.env`, select `API_PROVIDER=gemini` or `API_PROVIDER=openai`, and supply the corresponding API key. Keep `.env` private. Re-run `python src/embed_and_store.py` after changing the policy files; it rebuilds the local collection.

## Sample documents and checks

The `data/raw_docs/` folder contains `leave_policy.txt`, `reimbursement_policy.txt`, `it_equipment_policy.txt`, and `code_of_conduct.txt`. These cover leave, expenses, IT/equipment rules, and workplace conduct. `eval_examples.py` runs eight example questions through the pipeline and checks whether retrieved chunks contain the expected source and keywords. The documented demo run found the correct source in **8/8** cases and all expected keywords in **7/8**. Those checks measure retrieval, not the factual quality of generated answers; that run used passage-return mode.

## Repository map

| Path | Role |
| --- | --- |
| `data/raw_docs/` | Four sample policies |
| `src/ingest.py`, `src/embed_and_store.py` | Document indexing |
| `src/retrieve.py`, `src/generate.py`, `src/rag_pipeline.py` | Question answering |
| `app/chatbot_ui.py` | Streamlit interface |
| `eval_examples.py` | Example retrieval checks |
| `.env.example` | API configuration template |
| `STUDY_GUIDE_project2_policy_rag.md` | Detailed concepts and code walkthrough |

`vector_store/`, Python caches, and `.env` are generated or local files and are excluded from Git. The vector store is rebuilt by the quick-start command.
