# Tebra Clinical Knowledge Assistant

A production-pattern RAG (Retrieval-Augmented Generation) system that helps practice staff get instant, grounded answers from indexed clinical SOPs and policy documents.

Built as a demonstration of the data engineering patterns I'd bring to Tebra's ML team — specifically the retrieval infrastructure layer that sits between raw documents and LLM generation.

---

## Architecture

```
User query
    │
    ▼
┌─────────────────────┐
│  Embed query        │  sentence-transformers (all-MiniLM-L6-v2, local)
│  384-dim vector     │
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  ChromaDB           │  Cosine similarity search
│  Vector store       │  Top-3 chunks retrieved
│  (local, persisted) │
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  Context assembly   │  Retrieved chunks + query → structured prompt
│  + prompt builder   │  Grounded system prompt (no hallucination beyond KB)
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  Claude Sonnet 4    │  Generation — temperature 0, grounded on sources only
│  (Anthropic API)    │
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  Streamlit UI       │  Answer + retrieved chunks + pipeline trace + latencies
└─────────────────────┘
```

## Design decisions

**Real semantic embeddings, not keyword search**
Using `all-MiniLM-L6-v2` via sentence-transformers means queries like "how do I deal with a patient who won't pay?" correctly retrieve the billing dispute SOP — even though those exact words don't appear in the document.

**Grounded generation**
The system prompt explicitly constrains Claude to answer only from retrieved context. If the answer isn't in the knowledge base, the model says so. This is the most important production RAG requirement — hallucinated answers in a clinical context are unacceptable.

**Temperature 0**
Factual consistency over creativity. Every run of the same query returns the same answer — critical for staff trust.

**Explicit pipeline trace**
The UI surfaces retrieve latency, generate latency, and similarity scores for every chunk. In production, this is the data that feeds monitoring dashboards and catches retrieval degradation before it affects answer quality.

**Persistent ChromaDB**
The index is built once and persisted to disk. Subsequent runs skip re-embedding — important when the knowledge base scales to thousands of documents.

---

## Knowledge base

12 Tebra clinical SOPs across 6 categories:

| Category | Documents |
|---|---|
| Operations | New patient intake, appointment reminders, no-show policy |
| Billing | Insurance verification, billing disputes, prior authorization |
| Clinical | E-prescribing, patient discharge and follow-up, emergency protocol |
| Compliance | HIPAA data access controls |
| Administration | New provider onboarding |
| Communications | Patient portal message handling |

---

## Setup

**1. Clone and install**
```bash
git clone https://github.com/YOUR_USERNAME/tebra-rag-assistant.git
cd tebra-rag-assistant
pip install -r requirements.txt
```

**2. Set your Anthropic API key**
```bash
export ANTHROPIC_API_KEY=your_key_here
```

**3. Run**
```bash
streamlit run app.py
```

The first run downloads the embedding model (~90MB) and builds the ChromaDB index. Subsequent runs are instant.

---

## Project structure

```
tebra-rag/
├── app.py                    # Streamlit UI
├── src/
│   └── rag_engine.py         # Core RAG pipeline (embed → retrieve → generate)
├── data/
│   └── knowledge_base.json   # 12 indexed clinical SOPs
├── requirements.txt
└── README.md
```

---

## Extending this

**Add documents**
Add entries to `data/knowledge_base.json` and click "Rebuild index" in the sidebar.

**Swap the embedding model**
Change `EMBED_MODEL` in `rag_engine.py`. Larger models like `all-mpnet-base-v2` improve recall at the cost of speed.

**Add metadata filtering**
ChromaDB supports `where={"category": "Billing"}` filters — useful for role-based retrieval (billing staff only see billing docs).

**Connect to a real document store**
Replace the JSON loader in `_load_kb()` with a connector to Snowflake, S3, or a document management system.

---

## Related work

At CVS Health I built a similar RAG pipeline in production — ingesting CVS/Aetna insurance service documentation into Vertex AI Vector Search and enabling real-time semantic search for customer service representatives. This project applies the same architecture to Tebra's clinical operations context.

---

*Built by Chidvilas Tammireddy — Senior Data Engineer*
