# STUDY GUIDE — Company Policy Q&A Bot (RAG System)

**Who this is for:** An ECE graduate with almost no AI/LLM background who needs to explain this project confidently in a data science / AI interview at a firm like Tiger Analytics. Study this guide and you'll understand every file, every line, and every design decision well enough to defend them in a live conversation.

---

# Part 0 — Before You Start: Core Concepts From Absolute Zero

Before touching any code, you need to understand these ideas. Every one of them shows up directly in this project's files. Learn them here once and you'll see them referenced again and again in the code walkthroughs below.

---

## What is a Large Language Model (LLM)?

An **LLM** is a computer program trained on enormous amounts of text (books, websites, articles) that has learned one core skill: predicting the next most likely word given the words that came before it. When you type a question into ChatGPT, the LLM is essentially playing an extremely sophisticated game of "what word comes next?" over and over, until it has written a full, fluent answer. The important thing to understand is that **it doesn't "know" anything** — it doesn't look up facts in a database. It generates plausible-sounding text based on patterns it absorbed during training. This is both its strength (it writes fluently) and its weakness (it can sound confident while being completely wrong).

**Analogy:** Imagine someone who has read every textbook in a university library but has no internet connection. They can write beautifully about anything they read, but if you ask them about a specific company's internal policy that was never in any book, they'll guess — and their guess will sound just as confident as their real answers.

---

## What is "Hallucination"?

**Hallucination** is the term for when an LLM confidently makes up an answer that sounds correct but is actually wrong or completely fabricated. It doesn't "know" it's making things up — it's just doing its job of predicting plausible next words. For example, if you ask ChatGPT "What is Company X's leave policy?" and Company X's policy was never in its training data, it might invent a perfectly worded policy that sounds totally real but is 100% fictional.

**Why this is a real business risk:** If an employee asks an HR chatbot "How many sick days do I get?" and the bot hallucinates "30 days per year" when the real answer is 12, the employee might make decisions based on wrong information. In a consulting firm that sells trust and accuracy, this is unacceptable. That is exactly why this project exists — to prevent hallucination by grounding every answer in real documents.

---

## What does RAG stand for?

**RAG** stands for **Retrieval-Augmented Generation**. In one sentence: RAG is a technique that lets an LLM answer questions using YOUR actual documents instead of only what it memorized during training, which dramatically reduces hallucination.

The idea is simple: before the LLM generates an answer, you **retrieve** (look up) the most relevant pieces from your own documents, **augment** (add) them to the prompt, and then let the LLM **generate** an answer based on that specific evidence. The LLM is no longer guessing from memory — it's reading your documents and summarizing them.

---

## What is an Embedding? (The Most Important Concept)

An **embedding** is a list of numbers (called a **vector**) that captures the *meaning* of a piece of text. The model used in this project, `all-MiniLM-L6-v2`, converts any text into exactly **384 numbers**.

The magic is: texts with **similar meanings** produce **similar lists of numbers**, even if they use completely different words. For example, "How many vacation days do I get?" and "What is the annual leave entitlement?" look nothing alike as strings, but their embeddings would be very close together in number-space because they mean the same thing.

**The GPS analogy (use this in interviews):** Imagine every sentence gets converted into a set of GPS coordinates in a huge multidimensional map. Sentences about leave policies end up clustered in one neighborhood, sentences about password rules end up in another, and sentences about reimbursement are in a third. When a user asks a question, you convert that question to GPS coordinates and look at what's nearby — those nearby points are the relevant answers. This is how semantic search works: you search by *meaning*, not by matching exact words.

---

## What is Cosine Similarity?

**Cosine similarity** is a mathematical formula that measures how close two vectors are to each other — i.e., how similar in meaning two pieces of text are.

Imagine two arrows shot from the center of a compass. Cosine similarity measures the *angle* between those arrows. If they point in nearly the same direction (small angle), the similarity is close to 1 (very similar meanings). If they point in perpendicular directions (90° apart), the similarity is close to 0 (unrelated). If they point in opposite directions, the similarity is close to -1 (opposite meanings).

**Why cosine similarity specifically?** Because it only cares about *direction* (meaning), not *length* (how long the text is). A 10-word sentence and a 100-word paragraph about the same topic will have similar embeddings pointing in the same direction. Raw distance measurements would be distorted by length differences; cosine similarity ignores that.

In this project, when a user asks "How many leave days do I get?", the question gets converted to a vector, and cosine similarity is used to find which document chunks have the most similar vectors.

---

## What is a Vector Database?

A **vector database** is a special type of database built to store and search through embeddings efficiently. Unlike a regular database (like SQL/MySQL), which searches by exact keyword match ("find all rows where the column contains the word 'leave'"), a vector database searches by *meaning*.

**Why you can't use SQL:** If an employee asks "How much time off am I allowed?" and the document says "20 days of paid annual leave," a SQL keyword search would fail because the question uses "time off" while the document says "leave" — no keyword overlap. A vector database understands that "time off" and "annual leave" are semantically close and returns the right result.

This project uses **ChromaDB** as the vector database. ChromaDB is popular for small projects because it's simple, runs locally, and persists data to disk.

---

## What is Chunking?

**Chunking** is the process of splitting a long document into smaller pieces before embedding and storing it.

**Why you can't just feed a whole document to the model:** Embedding models like `all-MiniLM-L6-v2` have a maximum input length of about 512 tokens (roughly 350-400 words). If you try to embed a 3,000-word document in one shot, the model will silently truncate it and you'll lose most of the content. Even if the model could handle long documents, embedding a huge block of text produces a single "average" vector that blurs together multiple topics — making it less useful for precise retrieval.

By breaking the document into focused ~400-character chunks, each chunk covers one specific topic (e.g., "sick leave rules" or "password requirements"), and each gets its own precise embedding that accurately represents that specific topic. This makes retrieval much more precise.

---

## What is a Prompt Template?

A **prompt template** is the text you send to the LLM that tells it what to do and gives it the data to work with. The template in this project has three parts: (1) a system instruction defining the LLM's role, (2) the retrieved context from company documents, and (3) the user's question.

**Why the instructions matter as much as the data:** The LLM will generate a plausible-sounding answer regardless of what you tell it. If you just paste the context and question without instructions, the LLM might use outside knowledge, make things up, or give a vague answer. The specific instruction "Answer ONLY using the provided context. If the answer is not in the context, say you don't know" is what forces the LLM to stay grounded. This single instruction is the main defense against hallucination in a RAG system.

---

## What is Fallback Mode vs. LLM Mode?

This project has **two modes** of operation:

- **Fallback mode** (no API key configured): The system retrieves the most relevant chunks from the vector store and returns the raw chunk text directly as the "answer." There is no LLM involved — the user sees the original document text. This is useful for testing and for environments where no API key is available.

- **LLM mode** (API key configured): The system retrieves chunks, passes them to the LLM (Gemini or OpenAI) along with the question and strict instructions, and the LLM generates a natural-language answer. This is the intended production mode.

**Critical for your interview:** The evaluation results in this project were measured in **fallback mode** (no API key was present during testing). This means the evaluation checks whether the *retrieval* step found the right chunks — it does not evaluate the quality of the LLM's *generated answer*. This is still valuable (the retrieval is the hardest part of RAG to get right), but you should be honest about it if asked. Saying "I evaluated the retrieval accuracy because that's the foundation — the generation step is only as good as what you retrieve" is a strong, defensible answer.

---

# Part 1 — The Business Problem (Why This Project Exists)

## The Problem in Plain English

Employees at a company waste time digging through long policy documents — HR policies, IT acceptable-use policies, codes of conduct, reimbursement guides — just to find simple answers like "How many leave days do I get?" or "What's the password policy?" These documents can be 20+ pages long. Searching them manually is slow, and asking ChatGPT isn't safe because ChatGPT doesn't have access to your company's internal documents and might hallucinate a fake answer.

## Why RAG instead of just using ChatGPT?

Three reasons:

1. **Data privacy:** Company policies are internal documents. You can't paste them into ChatGPT (which is a third-party service) without risking data exposure. This project runs locally — your documents never leave your machine.

2. **Accuracy:** ChatGPT trained on internet data, not on your specific company's policies. If you ask ChatGPT "What's our reimbursement limit?" it'll guess. This project searches your actual documents and grounds every answer in real text.

3. **Traceability:** Every answer from this system comes with a source citation — it tells you exactly which document it came from. ChatGPT can't do that. This matters for compliance: if an employee makes a decision based on an answer, they need to verify it against the original policy.

## How to say this in an interview

"I built a Company Policy Q&A Bot using RAG — Retrieval-Augmented Generation. The business problem is that employees waste time searching through long policy documents for simple answers. My system lets them ask a plain-English question and get an accurate answer grounded in actual company documents, with the source cited. I chose RAG over fine-tuning or plain ChatGPT because the data is private, accuracy is critical, and every answer needs to be traceable to a specific document."

---

# Part 2 — Walkthrough of Every File (In Build Order)

This is the heart of the guide. Every file is covered with its real code, explanations, and interview callouts.

---

## File 1: `src/ingest.py`

**Purpose:** Load policy documents from `data/raw_docs/`, clean the text, split each document into overlapping chunks, and attach metadata (which file it came from and which chunk number it is) to each piece.

### How documents are loaded

```python
def load_documents(data_dir: str) -> List[Dict]:
    documents = []
    data_path = Path(data_dir)
    
    for file_path in sorted(data_path.iterdir()):
        if file_path.suffix.lower() == ".txt":
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
            documents.append({"content": content, "source": file_path.name})
```

This walks through `data/raw_docs/`, reads each `.txt` file, and stores its text content along with its filename. The filename is stored as `"source"` because later, when we answer a question, we need to tell the user *which document* the answer came from. Each document becomes a dictionary like `{"content": "COMPANY LEAVE POLICY...", "source": "leave_policy.txt"}`.

### How text is cleaned

```python
def clean_text(text: str) -> str:
    text = re.sub(r'\n{3,}', '\n\n', text)   # collapse 3+ newlines to 2
    text = re.sub(r'[ \t]+', ' ', text)        # collapse multiple spaces/tabs
    text = text.strip()
    return text
```

This removes junk from PDF extractions (extra blank lines, random spacing). It doesn't change the meaning of anything — it just makes the text uniform so that chunking works cleanly. Without this step, you might get weird chunks that are mostly whitespace.

### ⭐ How chunking works (likely interview question)

```python
def chunk_text(
    text: str,
    chunk_size: int = 400,
    chunk_overlap: int = 50,
) -> List[str]:
    chunks = []
    start = 0
    
    while start < len(text):
        end = start + chunk_size
        
        if end < len(text):
            for sep in ["\n\n", "\n", ". ", "! ", "? "]:
                last_sep = text.rfind(sep, start + chunk_size // 2, end)
                if last_sep != -1:
                    end = last_sep + len(sep)
                    break
        
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        
        start = end - chunk_overlap if end < len(text) else len(text)
    
    return chunks
```

This function walks through the document in steps of `chunk_size` characters, but it tries to break at natural boundaries — paragraphs (`\n\n`), new lines (`\n`), or sentence endings (`. `, `! `, `? `). This prevents splitting a sentence in half.

### ⭐ Why chunk overlap is used (interview question)

> **Interviewer:** "Why do you have overlap between chunks?"
>
> **Your answer:** "Without overlap, a sentence that falls exactly at a chunk boundary would be split across two chunks — and neither chunk would contain the full answer. By overlapping by 50 characters, content near boundaries appears in at least one chunk in its entirety, reducing the chance that a relevant answer is lost. This is a standard tradeoff: more overlap means better recall but more storage and slightly slower search."

The specific line in the code that implements this:

```python
start = end - chunk_overlap if end < len(text) else len(text)
```

Instead of jumping forward by the full `chunk_size`, we jump back by `chunk_overlap` characters, so the last 50 characters of one chunk appear as the first 50 characters of the next chunk.

### How metadata is attached

```python
for idx, chunk in enumerate(text_chunks):
    all_chunks.append({
        "text": chunk,
        "metadata": {
            "source": doc["source"],
            "chunk_index": idx,
        },
    })
```

Every chunk gets two pieces of metadata: `source` (e.g., `"leave_policy.txt"`) and `chunk_index` (e.g., `3`). This is how the system can trace an answer back to a specific document. When the Streamlit UI shows "Sources: leave_policy.txt" under an answer, it's using this metadata.

### Sanity check output

```python
if all_chunks:
    avg_length = sum(len(c["text"]) for c in all_chunks) / len(all_chunks)
    print(f"  Total chunks created: {len(all_chunks)}")
    print(f"  Average chunk length: {avg_length:.0f} characters")
```

This is a simple sanity check — if you get 0 chunks, something is wrong with your data directory. If the average length is way off from your `chunk_size` target, your documents might be very short or something went wrong with chunking. In this project, it created **63 chunks** with an average length of **310 characters**.

---

## File 2: `src/embed_and_store.py`

**Purpose:** Take the chunks from Step 1, convert each one into a 384-dimensional vector using the `all-MiniLM-L6-v2` model, and store them in ChromaDB so they can be searched later.

### ⭐ The embedding model name (interview question)

```python
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
```

This is a specific pre-trained model from sentence-transformers. The name tells you: it's a **MiniLM** architecture (small and fast), **L6** means 6 layers (lightweight), and **v2** is the version. It produces 384-dimensional vectors. It's free, runs locally, and needs no API key. This is the model used in both `embed_and_store.py` and `retrieve.py` — using the **same model for both** is critical (explained below).

### How the model is loaded

```python
def get_embedding_model() -> SentenceTransformer:
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return model
```

`SentenceTransformer` is the Python class from the `sentence-transformers` library. When you create it with `all-MiniLM-L6-v2`, it downloads the model weights (about 90MB) the first time, then loads them into memory. The model runs on your CPU — no GPU needed.

### ⭐ Why the same model must be used for documents and queries (interview question)

> **Interviewer:** "Why do you use the same embedding model for both the documents and the question?"
>
> **Your answer:** "Embeddings are only meaningful when compared within the same vector space. If I embedded documents with model A and queries with model B, the vectors would be incompatible — like measuring one distance in meters and another in miles, then comparing the numbers. Both the documents and the query must use the same model so that cosine similarity produces a valid, meaningful result."

The code makes this explicit:

```python
# The embedding model we use for both documents AND queries.
# Using the SAME model is critical: query and document embeddings must
# live in the same vector space to be comparable via cosine similarity.
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
```

### How chunks are embedded and stored

```python
chunk_texts = [chunk["text"] for chunk in chunks]
chunk_ids = [
    f"{chunk['metadata']['source']}_chunk_{chunk['metadata']['chunk_index']}"
    for chunk in chunks
]
chunk_metadatas = [chunk["metadata"] for chunk in chunks]

embeddings = model.encode(chunk_texts, show_progress_bar=True)

collection.add(
    ids=chunk_ids,
    embeddings=embeddings.tolist(),
    documents=chunk_texts,
    metadatas=chunk_metadatas,
)
```

Key things happening here:

1. **IDs** are constructed as `"leave_policy.txt_chunk_0"` — a unique identifier combining filename and chunk index.
2. **`model.encode()`** converts all chunk texts into vectors in one batch call (much faster than one-by-one).
3. **`collection.add()`** stores the embeddings, original texts, and metadata in ChromaDB.
4. **`embeddings.tolist()`** converts NumPy arrays to plain Python lists — ChromaDB requires this format.

After this runs, the `vector_store/` directory contains the persisted database. You only need to run this once — subsequent searches load from disk.

### Why persistence matters

```python
client = chromadb.PersistentClient(path=persist_directory)
```

`PersistentClient` saves the database to disk, unlike an in-memory client which would be lost when the program exits. This means you run `embed_and_store.py` once, and every future query just loads from disk without re-embedding everything.

---

## File 3: `src/retrieve.py`

**Purpose:** Given a user's question, convert it to a vector using the same embedding model, search the vector store for the most similar chunks, and return the top-k results.

### ⭐ How retrieval works (interview question)

```python
def retrieve_chunks(
    question: str,
    top_k: int = 3,
    persist_directory: str = "vector_store",
    collection_name: str = "policy_chunks",
) -> List[Dict]:
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    client = chromadb.PersistentClient(path=persist_directory)
    collection = client.get_collection(name=collection_name)
    
    query_embedding = model.encode([question])
    
    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=top_k,
    )
```

Step by step:
1. Load the **same** embedding model used in Step 2.
2. Connect to the **existing** ChromaDB on disk.
3. Convert the user's question into a vector using the model.
4. Ask ChromaDB: "Give me the 3 chunks (`n_results=top_k`) whose vectors are closest to this question vector."

ChromaDB uses cosine similarity by default, so it's finding the 3 chunks most similar in meaning to the question.

### What is top-k retrieval?

**Top-k retrieval** means "return the k most similar results." In this project, k=3. The tradeoff:

- **k too small (e.g., 1):** You might miss relevant information if the answer is spread across multiple chunks. Also, the LLM only sees one chunk, which might not have enough context.
- **k too large (e.g., 20):** You include too many irrelevant chunks, which wastes the LLM's context window and can confuse it (the LLM might focus on irrelevant text).
- **k=3** is a common sweet spot for small document sets — it gives the LLM enough context to synthesize an answer without overwhelming it with noise.

### How the score is calculated

```python
for i in range(len(results["ids"][0])):
    retrieved_chunks.append({
        "text": results["documents"][0][i],
        "score": 1 - results["distances"][0][i],  # Convert distance to similarity
        "metadata": results["metadatas"][0][i],
    })
```

ChromaDB returns **distances** (lower = more similar). The code converts this to **similarity** by doing `1 - distance`, so higher scores mean more relevant. A score of 0.5 means the chunk is fairly relevant; a score close to 0 means it's barely related.

### Debugging output

```python
print(f"\n  Retrieved {len(retrieved_chunks)} chunks:")
for idx, chunk in enumerate(retrieved_chunks):
    print(f"    Chunk {idx + 1}:")
    print(f"      Source: {chunk['metadata']['source']}")
    print(f"      Score: {chunk['score']:.4f}")
    print(f"      Text preview: {chunk['text'][:120]}...")
```

This print output is extremely valuable during development and demos. When you run a query, you can immediately see which chunks were retrieved, from which document, and with what similarity score. If the system gives a wrong answer, you can check whether the right chunk was retrieved but poorly summarized, or whether the wrong chunk was retrieved entirely.

---

## File 4: `src/generate.py`

**Purpose:** Take the retrieved chunks and user question, build a prompt that instructs the LLM to answer based only on that context, and call the LLM (or fall back to raw chunks if no API key is present).

### How the prompt is built

```python
def build_prompt(question: str, retrieved_chunks: List[Dict]) -> str:
    context_parts = []
    for idx, chunk in enumerate(retrieved_chunks, 1):
        source = chunk["metadata"]["source"]
        context_parts.append(f"[Source {idx}: {source}]\n{chunk['text']}")
    
    context_text = "\n\n---\n\n".join(context_parts)
    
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
```

Notice the structure:
- The retrieved chunks are labeled with `[Source 1: leave_policy.txt]` etc., so the LLM can reference them.
- The chunks are separated by `---` dividers for clarity.
- The question is placed after the context, following standard prompt engineering conventions (context first, then question).

### ⭐ The "only use context" instruction (interview question)

> **Interviewer:** "How do you prevent hallucination?"
>
> **Your answer:** "The main defense is the prompt instruction. In `generate.py`, I explicitly tell the LLM: 'Answer ONLY using the provided context. If the answer is not in the context, say you don't know — do not make up an answer.' This forces the LLM to ground every answer in the retrieved document chunks. Without this instruction, the LLM would use its own training data and might confidently make up wrong answers. This is the core value proposition of RAG — you're constraining the LLM to work with verified data instead of its own memory."

### How generate.py decides between modes

```python
def generate_answer(question: str, retrieved_chunks: List[Dict]) -> str:
    load_dotenv()
    
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("OPENAI_API_KEY")
    api_provider = os.getenv("API_PROVIDER", "gemini")
    
    prompt = build_prompt(question, retrieved_chunks)
    
    if api_key and api_provider == "gemini":
        return _call_gemini_api(prompt, api_key)
    elif api_key and api_provider == "openai":
        return _call_openai_api(prompt, api_key)
    else:
        return _fallback_answer(retrieved_chunks)
```

The decision logic is straightforward:
1. Load the `.env` file using `python-dotenv`.
2. Check if `GEMINI_API_KEY` or `OPENAI_API_KEY` exists.
3. If a key exists and provider is `"gemini"`, call the Gemini API.
4. If a key exists and provider is `"openai"`, call an OpenAI-compatible API.
5. If **no key exists**, use the fallback.

**Key point for interviews:** The API key is **never hardcoded** in the source code. It's loaded from the `.env` file via `os.getenv()`, which is a security best practice. You can explain this as: "I used environment variables with python-dotenv so the API key stays out of version control and source code."

### What the fallback returns

```python
def _fallback_answer(retrieved_chunks: List[Dict]) -> str:
    if not retrieved_chunks:
        return "No relevant information found in the company documents."
    
    best_chunk = retrieved_chunks[0]
    source = best_chunk["metadata"]["source"]
    
    return (
        f"[No LLM API configured — showing raw retrieval result]\n\n"
        f"{best_chunk['text']}\n\n"
        f"(Source: {source})"
    )
```

In fallback mode, the system returns the **text of the single best chunk** (the one with the highest similarity score, `retrieved_chunks[0]`) along with its source. The `[No LLM API configured]` label makes it clear to the user that they're seeing raw document text, not a generated summary.

**Important:** Fallback mode is still doing real retrieval — it's finding the right chunk using the full RAG pipeline. It's just skipping the final LLM generation step. This is why the evaluation numbers are still meaningful even in fallback mode.

---

## File 5: `src/rag_pipeline.py`

**Purpose:** Wire the retrieval step and the generation step into a single function that the Streamlit app (and the evaluation script) can call with one line.

### The single entry point function

```python
def answer_question(
    question: str,
    top_k: int = 3,
    persist_directory: str = "vector_store",
) -> Dict:
    # Step A: Retrieve the most relevant chunks from the vector store
    retrieved_chunks = retrieve_chunks(
        question=question,
        top_k=top_k,
        persist_directory=persist_directory,
    )
    
    # Step B: Generate an answer using the LLM
    answer = generate_answer(question, retrieved_chunks)
    
    # Step C: Extract unique source document names for citation
    sources = list(set(
        chunk["metadata"]["source"] for chunk in retrieved_chunks
    ))
    
    return {
        "answer": answer,
        "sources": sources,
        "retrieved_chunks": retrieved_chunks,
    }
```

This is the entire RAG loop in 3 steps:
1. **Retrieve** — find the 3 most relevant chunks from the vector store.
2. **Generate** — pass those chunks to the LLM (or return them raw in fallback mode).
3. **Cite** — extract the unique source document names.

The return value is a dictionary with three keys: `answer` (the text shown to the user), `sources` (list of document names shown under the answer), and `retrieved_chunks` (the raw data, useful for debugging and evaluation).

### ⭐ How citation tracking works (interview question)

> **Interviewer:** "How do you track which document the answer came from?"
>
> **Your answer:** "Metadata is attached to every chunk during the ingestion step — specifically the source filename and chunk index. When chunks are stored in ChromaDB, this metadata travels with them. During retrieval, the metadata comes back with the results. In `rag_pipeline.py`, I extract the unique source filenames from the retrieved chunks' metadata and return them as a list. The Streamlit UI then displays these source names under the answer, so the employee can verify the answer against the original document."

---

## File 6: `app/chatbot_ui.py`

**Purpose:** The user-facing Streamlit web app — a chat interface where employees type questions and see answers with source citations.

### Page setup

```python
def setup_page():
    st.set_page_config(
        page_title="Company Policy Q&A Bot",
        page_icon="🤖",
        layout="centered",
    )
    st.title("📋 Company Policy Q&A Bot")
    
    st.markdown(
        "*This assistant answers employee policy questions instantly, "
        "with every answer grounded in an actual company document.*"
    )
    st.divider()
```

The business value statement at the top is intentional — it immediately tells the user what this tool does and why it's trustworthy (grounded in real documents).

### Example questions as buttons

```python
example_questions = [
    "How many leave days do I get per year?",
    "What is the reimbursement process for travel?",
    "What are the password requirements?",
    "How do I report a workplace harassment incident?",
]

cols = st.columns(len(example_questions))
for idx, (col, question) in enumerate(zip(cols, example_questions)):
    with col:
        if st.button(question, key=f"example_{idx}", use_container_width=True):
            st.session_state.chat_history.append({"role": "user", "content": question})
            st.rerun()
```

These clickable buttons make demos smoother — instead of typing, you can click one and the question is instantly submitted. `st.rerun()` tells Streamlit to re-execute the app so the question appears in the chat immediately.

### The chat loop

```python
if user_question:
    st.session_state.chat_history.append({
        "role": "user",
        "content": user_question,
    })
    with st.chat_message("user"):
        st.markdown(user_question)
    
    with st.chat_message("assistant"):
        with st.spinner("Searching policy documents..."):
            try:
                result = answer_question(user_question)
                answer = result["answer"]
                sources = result["sources"]
            except Exception as e:
                answer = f"Sorry, an error occurred: {str(e)}"
                sources = []
        
        st.markdown(answer)
        display_sources(sources)
    
    st.session_state.chat_history.append({
        "role": "assistant",
        "content": answer,
        "sources": sources,
    })
```

This is the core of the UI. When the user submits a question:
1. The question is added to chat history and displayed as a user message.
2. A spinner ("Searching policy documents...") appears while the RAG pipeline runs.
3. `answer_question()` is called — this is the single entry point from `rag_pipeline.py`.
4. The answer and sources are displayed.
5. The assistant's response is saved to chat history.

### Source display

```python
def display_sources(sources: list):
    if sources:
        with st.expander("📄 Sources", expanded=False):
            for source in sources:
                st.markdown(f"- **{source}**")
```

The sources are shown in a collapsible "Sources" section under the answer. This is important for trust and traceability — the employee can click to see exactly which documents the answer was based on.

---

## File 7: `eval_examples.py`

**Purpose:** A simple evaluation script that runs 8 manually crafted questions through the pipeline and checks whether the right document chunks were retrieved.

### The test cases

```python
EVAL_CASES = [
    {
        "question": "How many annual leave days do I get per year?",
        "expected_keywords": ["20 days"],
        "expected_source": "leave_policy.txt",
    },
    {
        "question": "How many sick leave days am I entitled to?",
        "expected_keywords": ["12 days", "sick"],
        "expected_source": "leave_policy.txt",
    },
    # ... (8 total cases)
]
```

Each test case has three parts:
- **question:** What to ask the system.
- **expected_keywords:** Specific words/phrases that should appear in the retrieved chunks (proving the right content was found).
- **expected_source:** Which document file the answer should come from.

### How the evaluation works

```python
result = answer_question(question)

all_chunk_text = " ".join(
    chunk["text"].lower() for chunk in result["retrieved_chunks"]
)

source_match = expected_source in result["sources"]
```

For each test case:
1. It runs the full pipeline (same as what the Streamlit app does).
2. It concatenates all retrieved chunk texts and checks whether the expected keywords appear in them.
3. It checks whether the expected source document is among the retrieved chunks' sources.

### ⭐ Honest evaluation (interview talking point)

> **Interviewer:** "How did you evaluate this system?"
>
> **Your answer:** "I wrote 8 manually crafted question/expected-answer pairs — each question targets a specific fact from a specific document. I ran each through the pipeline and checked two things: (1) did the right source document get retrieved, and (2) do the retrieved chunks contain the expected keywords. The results were 8/8 for source accuracy and 7/8 for keyword accuracy. This is a small manual sanity check, not a rigorous benchmark — but it demonstrates that the retrieval is working correctly for the kinds of questions the system is designed to handle."

---

## File 8: `data/raw_docs/` (4 Policy Documents)

**Purpose:** The source documents that the RAG system searches through.

| File | Topics Covered | Key Facts You Should Know |
|------|---------------|---------------------------|
| `leave_policy.txt` | Annual leave (20 days), sick leave (12 days), personal leave (3 days), parental leave (16 weeks primary / 4 weeks secondary), bereavement leave (5 days) | Most of the eval questions target this file |
| `it_equipment_policy.txt` | Equipment provision, BYOD, password policy (12 chars, 90-day rotation, MFA), email, internet, VPN | Password and BYOD questions come from here |
| `code_of_conduct.txt` | Professional behavior, anti-harassment (zero tolerance), confidentiality, conflict of interest, reporting violations (ethics hotline) | Harassment reporting question comes from here |
| `reimbursement_policy.txt` | Travel ($200/night domestic, $350/night international), meals ($75/day domestic), office supplies, submission (30-day deadline) | Hotel and late submission questions come from here |

These documents were **generated from scratch** (not downloaded from real companies). The reason: generated documents give full control over specific numbers and details, which makes evaluation meaningful. You can verify the system retrieves "20 days" for annual leave because you wrote that fact yourself.

---

## File 9: `requirements.txt`

```
sentence-transformers>=2.2.0
chromadb>=0.4.0
streamlit>=1.28.0
requests>=2.31.0
python-dotenv>=1.0.0
PyPDF2>=3.0.0
```

Each dependency maps to a specific role:
- **sentence-transformers**: Provides the embedding model (`all-MiniLM-L6-v2`).
- **chromadb**: The vector database for storing and searching embeddings.
- **streamlit**: The web framework for the chat UI.
- **requests**: HTTP library for calling the Gemini/OpenAI API.
- **python-dotenv**: Loads `.env` files so API keys stay out of source code.
- **PyPDF2**: Optional — for reading PDF documents (not needed for this project's .txt files).

---

## File 10: `.env.example`

```
API_PROVIDER=gemini
GEMINI_API_KEY=your-gemini-api-key-here
```

This is a template. The user copies it to `.env` and fills in their real API key. The `.env` file is listed in `.gitignore` so it never gets committed to version control — this is a standard security practice.

---

# Part 3 — The Results, Explained Like You'd Say It Out Loud

## The Actual Numbers

The evaluation ran 8 test cases and produced these results:

| Metric | Result |
|--------|--------|
| Correct source retrieved | **8/8 (100%)** |
| All keywords found in chunks | **7/8 (87.5%)** |

The one keyword failure was Test Case 5 ("How do I report harassment at the workplace?"). The system correctly identified `code_of_conduct.txt` as the source, and found keywords "report" and "ethics hotline," but missed "zero tolerance" because that phrase was in a chunk outside the top-3 retrieval. The source was still correct.

## How to say this in an interview

"I tested the system against 8 manually written question/expected-answer pairs. For each question, I checked two things: whether the right source document was retrieved (source accuracy) and whether the retrieved chunks contained the expected factual keywords (keyword accuracy). The results were 8 out of 8 for source accuracy — meaning every question retrieved the correct policy document — and 7 out of 8 for keyword accuracy. The one keyword miss was because the phrase 'zero tolerance' was in a chunk outside the top-3 retrieval window, but the correct source document was still identified."

## Were these results measured in fallback mode or LLM mode?

**Fallback mode.** When the evaluation was run, no API key was configured, so the system operated in fallback mode. This means:

- The evaluation tests the **retrieval quality** — did the system find the right chunks?
- It does **not** test the **generation quality** — how well the LLM summarizes those chunks into a natural answer.

This is actually the right thing to evaluate first, because the entire system depends on retrieval. If you retrieve the wrong chunks, the LLM generates a great-sounding answer to the wrong question — which is worse than useless. The retrieval step is the foundation.

## What this evaluation does and doesn't prove

**It proves:** The embedding model and vector store are working correctly. Semantic similarity search finds the right document chunks for specific, factual questions.

**It doesn't prove:** The system works well for vague, complex, or multi-part questions. It doesn't test the quality of LLM-generated answers. It doesn't test edge cases like contradictory information across documents. It's 8 hand-crafted examples, not a statistical benchmark.

**And that's okay.** In an interview, saying "This is a manual sanity check that validates the retrieval foundation. For a production system, I'd build a larger test set with edge cases, ambiguous questions, and out-of-scope questions to test the 'I don't know' behavior — but for a portfolio project, this 8-case eval demonstrates the core pipeline works" is a strong, mature answer.

---

# Part 4 — Likely Interview Questions & Model Answers

---

### Q1: "Walk me through your project."

**Model answer:**
"This is a Company Policy Q&A Bot built with RAG — Retrieval-Augmented Generation. The problem it solves is that employees waste time searching through long policy documents for simple answers. The system has five steps:

1. **Ingest and chunk** — I load policy documents, clean the text, and split them into ~400-character overlapping chunks.
2. **Embed and store** — Each chunk gets converted to a 384-dimensional vector using the `all-MiniLM-L6-v2` model and stored in ChromaDB.
3. **Retrieve** — When an employee asks a question, the question gets embedded with the same model, and cosine similarity finds the 3 most relevant chunks.
4. **Generate** — The chunks are passed to an LLM (Gemini) with strict instructions to only answer from the provided context.
5. **Display** — A Streamlit chat interface shows the answer with source citations.

The key insight of RAG is that it grounds every answer in real documents, preventing the LLM from hallucinating."

---

### Q2: "Why RAG instead of just fine-tuning a model on your documents?"

**Model answer:**
"Three reasons. First, fine-tuning requires you to retrain the model, which is expensive and slow — RAG lets you update documents without retraining anything, just re-embed and re-store. Second, fine-tuning makes the model 'memorize' your data, but it still can't point you to a specific source document. RAG retrieves the actual chunks and cites the source, which is essential for a policy Q&A system where employees need to verify answers. Third, fine-tuning with a small dataset (4 documents) is likely to overfit and produce poor results. RAG is simpler, cheaper, and more maintainable for this use case."

---

### Q3: "What is an embedding? Explain it to me like I'm not technical."

**Model answer:**
"Imagine every sentence gets converted into a set of 384 numbers — like GPS coordinates, but in a 384-dimensional space instead of 3. The magic is that sentences with similar meanings end up as nearby coordinates, even if they use completely different words. So 'How many leave days do I get?' and 'What is the annual leave entitlement?' would have very similar coordinates because they mean the same thing. This lets the system search by meaning rather than by keyword matching."

---

### Q4: "Why do you use the same embedding model for documents and queries?"

**Model answer:**
"Because embeddings are only meaningful when compared within the same vector space. If I embed documents with one model and queries with a different model, the vectors are incompatible — they're essentially measuring meaning in different 'languages.' Cosine similarity would produce garbage results. Both must use the same model so the geometric relationships accurately reflect semantic similarity. In my code, both `embed_and_store.py` and `retrieve.py` reference the same constant: `EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"`."

---

### Q5: "Why did you choose a chunk size of 400 characters?"

**Model answer:**
"The embedding model `all-MiniLM-L6-v2` has a maximum input length of about 512 tokens, which translates to roughly 350-400 words. I chose 400 characters (roughly 70-80 words) to stay well within that limit while still being long enough to contain a complete thought — like a full paragraph about sick leave rules. Smaller chunks are more precise for retrieval but might miss context; larger chunks fit more context but dilute the semantic signal. 400 characters is a practical sweet spot for documents of this size."

---

### Q6: "Why do you use overlap between chunks?"

**Model answer:**
"Without overlap, a sentence or paragraph that falls exactly at a chunk boundary would be split across two chunks — neither of which would contain the full answer. By overlapping 50 characters, content near boundaries appears in at least one chunk in its entirety. It's a tradeoff: more overlap means better recall but more storage and slightly more computation. 50 characters is enough to cover one partial sentence."

---

### Q7: "What is top-k retrieval and why k=3?"

**Model answer:**
"Top-k retrieval means returning the k most similar chunks from the vector store. I chose k=3 because for a small document set of 4 policies, 3 chunks give the LLM enough context to synthesize a complete answer without overwhelming it with irrelevant text. If I used k=1, I might miss information that spans multiple chunks. If I used k=20, I'd include mostly irrelevant chunks that waste the LLM's attention and could confuse it. K=3 is a common starting point; in production, you'd tune this with a validation set."

---

### Q8: "How do you prevent hallucination?"

**Model answer:**
"The main defense is the prompt instruction in `generate.py`. I explicitly tell the LLM: 'Answer ONLY using the provided context. If the answer is not in the context, say you don't know — do not make up an answer.' This forces the LLM to ground every answer in the retrieved document chunks rather than using its own training data. The retrieval step is also critical — by only feeding relevant chunks as context, I minimize the LLM's opportunity to go off-script. Together, the retrieval constrains what information is available, and the prompt constrains how the LLM uses it."

---

### Q9: "What happens if the answer isn't in any document?"

**Model answer:**
"The prompt instruction tells the LLM to say 'I don't have that information in the available documents' rather than making something up. This is the desired behavior — a polite 'I don't know' is always better than a confident wrong answer. In fallback mode (no API key), the system would still return the closest chunk even if it's not a great match, which is a limitation — the similarity score would be low and that could be used as an additional signal that the answer might not be in the documents."

---

### Q10: "What is fallback mode and why does your system have it?"

**Model answer:**
"Fallback mode is what happens when no API key is configured. Instead of calling an LLM to generate a natural-language answer, the system returns the raw text of the most relevant chunk directly. It's still doing real retrieval — finding the right chunk using cosine similarity — it's just skipping the final generation step. I built it this way so the pipeline works end-to-end for testing and demos without requiring anyone to set up an API key. It also makes the evaluation meaningful even without an LLM."

---

### Q11: "Were your eval results measured with or without the LLM generating answers?"

**Model answer:**
"Without the LLM — in fallback mode. The evaluation checks retrieval accuracy: did the system find the right chunks from the right documents? This is the most important thing to get right, because if you retrieve the wrong chunks, even a perfect LLM will generate a great-sounding wrong answer. The generation step is only as good as what you retrieve. I measured 8/8 for source accuracy and 7/8 for keyword accuracy, validating that the retrieval foundation is solid."

---

### Q12: "What if two documents contradict each other?"

**Model answer:**
"This is a real limitation. Currently, if the leave policy says 20 days and an old document says 15 days, the system might retrieve both chunks and the LLM would try to synthesize them — potentially giving a confused answer. In a production system, I'd add: (1) document versioning so outdated policies are removed, (2) a confidence threshold so low-scoring chunks are filtered out, and (3) metadata about document priority so newer documents take precedence."

---

### Q13: "How would you handle a question that needs information from two different documents?"

**Model answer:**
"With k=3, the system already has some ability to pull from multiple documents — if a question touches on both leave and reimbursement, the top 3 chunks might come from both files. But for genuinely complex multi-part questions, I'd add a query decomposition step that splits the question into sub-questions, runs each through retrieval separately, and merges the results. That's beyond the scope of this project, but it's a natural next step."

---

### Q14: "How would you scale this to 10,000 documents?"

**Model answer:**
"Several things would change. First, I'd move from ChromaDB (great for small projects) to something like Pinecone, Weaviate, or Qdrant that handle millions of vectors efficiently. Second, I'd add hierarchical indexing — group documents by department or topic and search within relevant groups first. Third, I'd add metadata filtering so you can pre-filter by document type before doing similarity search. Fourth, I'd use batch embedding with GPU acceleration for the ingestion step, since embedding 10,000 documents on CPU would be slow. And I'd add a reranking step — retrieve the top 20 with cosine similarity, then use a cross-encoder model to rerank them down to the top 3."

---

### Q15: "What would you add with more time?"

**Model answer:**
"Three things, in priority order: (1) **Reranking** — after retrieving top-20 chunks with fast cosine similarity, use a cross-encoder model to rerank them to top-3 for better precision. (2) **Conversational memory** — currently each question is independent; I'd add the chat history to the prompt so follow-up questions like 'What about for part-time employees?' work correctly. (3) **Better evaluation** — build a larger test set with edge cases: vague questions, out-of-scope questions (to test 'I don't know'), and multi-document questions. I'd also measure the quality of the LLM-generated answers, not just retrieval accuracy."

---

# Part 5 — Glossary

Every technical term used in this guide, in alphabetical order:

**Chunk** — A small piece of a document (typically 300-500 characters) created by splitting a long document. Each chunk gets its own embedding and is stored separately so it can be retrieved independently.

**Chunk Overlap** — When splitting a document into chunks, the last N characters of one chunk are repeated at the start of the next chunk. This ensures that content near chunk boundaries (which would otherwise be split across two chunks) appears in at least one chunk in its entirety.

**ChromaDB** — An open-source vector database. It stores embeddings (vectors), the original text, and metadata, and supports fast similarity searches. Used in this project because it's simple, runs locally, and persists data to disk.

**Context Window** — The maximum amount of text an embedding model or LLM can process in a single input. For `all-MiniLM-L6-v2`, this is approximately 512 tokens. Text beyond this limit is silently truncated.

**Cosine Similarity** — A mathematical measure of how similar two vectors are, based on the angle between them. Ranges from -1 (opposite) to 1 (identical). Preferred over raw distance because it's unaffected by vector magnitude and only measures directional similarity (i.e., meaning).

**Embedding** — A list of numbers (a vector) that captures the semantic meaning of a piece of text. Created by running text through an embedding model like `all-MiniLM-L6-v2`. Similar meanings produce similar embeddings, enabling semantic search.

**Fallback Mode** — The operating mode when no LLM API key is configured. The system retrieves the most relevant chunk and returns its raw text as the answer, without LLM generation. Still performs real retrieval — just skips the final generation step.

**Hallucination** — When an LLM confidently generates an answer that sounds correct but is factually wrong or completely fabricated. A core problem that RAG systems are designed to prevent.

**LLM (Large Language Model)** — A model trained on massive amounts of text that predicts the next most likely word, enabling it to generate fluent, human-like text. Examples: GPT-4, Gemini, Llama. Used in RAG for the "generation" step.

**Metadata** — Extra information attached to each chunk (in this project: source filename and chunk index). Traveled with the chunk through the vector store, enabling source citation in the final answer.

**Prompt Template** — The text sent to the LLM that includes the role instruction, retrieved context, and user question. The instructions in the prompt (especially "only answer from context") are critical for preventing hallucination.

**RAG (Retrieval-Augmented Generation)** — A technique where relevant documents are retrieved first and passed to an LLM as context for generating an answer. Combines the accuracy of document lookup with the fluency of LLM generation.

**Semantic Search** — Searching by meaning rather than by exact keyword match. Enabled by embeddings and cosine similarity: two pieces of text about the same topic are found even if they use different words.

**Sentence-Transformers** — A Python library for creating embeddings. Provides pre-trained models like `all-MiniLM-L6-v2` that convert text to vectors.

**Temperature** — A parameter in LLM generation (set to 0.3 in this project) that controls randomness. Lower temperature = more deterministic, factual answers. Higher temperature = more creative, varied output. For a policy Q&A bot, low temperature is correct because you want factual, consistent answers.

**Token** — The basic unit of text that an embedding model or LLM processes. Roughly equivalent to a word or part of a word. The embedding model's context window is measured in tokens (512 for `all-MiniLM-L6-v2`).

**Top-k Retrieval** — Returning the k most similar results from a similarity search. In this project, k=3 means the 3 chunks with the highest cosine similarity scores are returned.

**Vector** — A list of numbers that represents something (in this project, a piece of text). The 384 numbers produced by `all-MiniLM-L6-v2` form a vector. Vectors with similar meaning are close together in vector space.

**Vector Database** — A database optimized for storing and searching vectors by similarity. Unlike SQL databases (which search by exact keyword match), vector databases search by meaning using cosine similarity.

**Vector Space** — The mathematical space in which embeddings exist. Each dimension represents some abstract feature of meaning. In this project, the space has 384 dimensions — far too many for humans to visualize, but mathematically well-defined for cosine similarity calculations.

**`all-MiniLM-L6-v2`** — The specific embedding model used in this project. It's a lightweight model from sentence-transformers that converts text into 384-dimensional vectors. Free, runs on CPU, no API key needed.

**`.env` file** — A file that stores environment variables (like API keys). Not committed to version control (listed in `.gitignore`). Loaded by `python-dotenv` at runtime so secrets stay out of source code.

**python-dotenv** — A Python library that loads key-value pairs from a `.env` file into environment variables, so API keys and other secrets can be accessed via `os.getenv()` without being hardcoded.

---

*End of Study Guide. Go ace that interview.*
