# GDPR RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that answers questions about the
General Data Protection Regulation (GDPR) from a source PDF, grounding its
answers in retrieved passages instead of relying only on the language model's
parametric knowledge.

This was my final project for a Generative AI certification. It was built
end to end in a Jupyter notebook: document ingestion, chunking, embeddings,
vector search, answer generation with source citations, evaluation, and a
conversational layer with memory.

## What it does

- Loads an 88-page GDPR document (`GDPRdocument.pdf`) and splits it into
  overlapping chunks (300 characters, 50 characters of overlap) with
  LangChain's `RecursiveCharacterTextSplitter`.
- Embeds the chunks with OpenAI `text-embedding-3-small` and indexes them in
  a local FAISS vector store.
- Retrieves the most relevant passages for a question (top-k similarity
  search) and generates an answer with GPT-4o-mini / GPT-4 at temperature 0,
  keeping responses factual and reproducible.
- Checks and reports the cited source document alongside each answer.
- Traces runs with LangSmith for observability and debugging.
- Supports follow-up questions in a conversation: a LangGraph `StateGraph`
  with a `MemorySaver` checkpointer keeps chat history per thread, so
  questions like "Who does it apply to?" resolve against the previous turn.

## Architecture

```mermaid
flowchart LR
    A[GDPR PDF] --> B[PyPDFLoader]
    B --> C[Chunking<br/>300 chars / 50 overlap]
    C --> D[OpenAI embeddings<br/>text-embedding-3-small]
    D --> E[(FAISS vector store)]
    F[User question] --> G[Retriever<br/>top-k similarity search]
    E --> G
    G --> H[GPT-4o-mini / GPT-4<br/>temperature 0]
    H --> I[Answer + cited source]
    J[LangGraph + MemorySaver] -. conversation memory .-> F
    K[LangSmith] -. tracing .-> H
```

## Tech stack

| Layer | Technology |
| --- | --- |
| Language | Python (Jupyter Notebook) |
| Orchestration | LangChain, LangGraph |
| Embeddings | OpenAI `text-embedding-3-small` |
| Vector store | FAISS (local) |
| Generation | GPT-4o-mini / GPT-4 (temperature 0) |
| Document loading | PyPDFLoader |
| Observability | LangSmith |
| Evaluation | ROUGE-L against reference answers |

## Evaluation

The notebook evaluates the RAG chain on a small set of five question-answer
pairs written from the GDPR document, covering the regulation's purpose, who
it applies to, the definition of personal data, lawful bases for processing,
and individual rights.

- **Average ROUGE-L F-measure: 0.4056** across the five questions.
- Answers were also reviewed qualitatively for coherence, completeness,
  relevance, and adherence to the retrieved context.

ROUGE-L measures overlap with a reference answer rather than factual
correctness, so it is treated here as a rough signal alongside the
qualitative review, not as a definitive quality score.

## Example questions

- What is the main purpose of the General Data Protection Regulation (GDPR)?
- Who does the GDPR apply to?
- What is "personal data" under the GDPR?
- What are the lawful bases for processing personal data according to GDPR?
- What rights do individuals have under the GDPR?

## Running the notebook

The project lives in
[`GDPR_Notebook_GenAI_final.ipynb`](GDPR_Notebook_GenAI_final.ipynb).

1. Install the dependencies used in the notebook:

   ```bash
   pip install langchain langchain-openai langchain-community langgraph \
       faiss-cpu pypdf rouge-score
   ```

2. Set your API keys as environment variables — never hard-code them:

   ```bash
   export OPENAI_API_KEY="your-openai-key"
   export LANGSMITH_API_KEY="your-langsmith-key"   # optional, for tracing
   ```

3. Place the GDPR source document next to the notebook as
   `GDPRdocument.pdf` and update `pdf_path` in the notebook if you keep it
   elsewhere. (The notebook was developed in a hosted lab environment, so
   the original path points to that workspace.)
4. Run the cells top to bottom: ingestion and indexing first, then the RAG
   chain, evaluation, and finally the LangGraph conversational version.

## Project files

| File | Description |
| --- | --- |
| `GDPR_Notebook_GenAI_final.ipynb` | The full project notebook |
| `README.md` | This file |

## Limitations and next steps

- The source PDF is not versioned in this repository, so the notebook needs
  it supplied locally before it can run.
- Evaluation uses only five reference Q&A pairs; a larger test set with
  retrieval metrics (context precision/recall) and faithfulness checks would
  give a stronger quality signal.
- The FAISS index is rebuilt in memory each run; persisting it would speed
  up startup.
- A natural next step is wrapping the chain in a small API or chat UI
  (e.g. FastAPI + a simple front end) instead of a notebook-only interface.

## Author

**Guilherme Faria** — Data Scientist / AI Engineer
[LinkedIn](https://www.linkedin.com/in/guilherme-faria-2603) ·
[GitHub](https://github.com/guikingsfaria)
