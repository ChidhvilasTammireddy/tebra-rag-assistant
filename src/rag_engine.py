"""
rag_engine.py
-------------
Core RAG pipeline for the Tebra Clinical Knowledge Assistant.

Pipeline:
  1. Ingest  — load JSON docs, chunk, embed with sentence-transformers
  2. Retrieve — embed query, cosine search in ChromaDB
  3. Generate — send retrieved context + query to Claude API
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import anthropic
import chromadb
from chromadb.utils import embedding_functions
from sentence_transformers import SentenceTransformer


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

COLLECTION_NAME = "tebra_knowledge_base"
EMBED_MODEL = "all-MiniLM-L6-v2"          # fast, good quality, runs fully local
CLAUDE_MODEL = "claude-sonnet-4-6"  # Anthropic Sonnet 4
TOP_K = 3                                  # chunks to retrieve per query
KB_PATH = Path(__file__).parent.parent / "data" / "knowledge_base.json"


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class RetrievedChunk:
    doc_id: str
    title: str
    category: str
    content: str
    similarity: float   # 0–1, higher = more relevant


@dataclass
class RAGResponse:
    answer: str
    chunks: list[RetrievedChunk]
    latency_ms: dict[str, int]   # retrieve_ms, generate_ms, total_ms


# ---------------------------------------------------------------------------
# RAG Engine
# ---------------------------------------------------------------------------

class TebraRAGEngine:
    """
    End-to-end RAG engine.

    Usage:
        engine = TebraRAGEngine()
        engine.build_index()          # once at startup
        response = engine.query("How do I handle a billing dispute?")
    """

    def __init__(self, persist_dir: str = ".chroma"):
        self.persist_dir = persist_dir
        self._client: Optional[chromadb.PersistentClient] = None
        self._collection = None
        self._embed_model: Optional[SentenceTransformer] = None
        self._anthropic: Optional[anthropic.Anthropic] = None

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def _get_client(self) -> chromadb.PersistentClient:
        if self._client is None:
            self._client = chromadb.PersistentClient(path=self.persist_dir)
        return self._client

    def _get_embed_model(self) -> SentenceTransformer:
        if self._embed_model is None:
            self._embed_model = SentenceTransformer(EMBED_MODEL)
        return self._embed_model

    def _get_anthropic(self) -> anthropic.Anthropic:
        if self._anthropic is None:
            api_key = os.environ.get("ANTHROPIC_API_KEY")
            if not api_key:
                raise EnvironmentError(
                    "ANTHROPIC_API_KEY environment variable not set. "
                    "Run: export ANTHROPIC_API_KEY=your_key"
                )
            self._anthropic = anthropic.Anthropic(api_key=api_key)
        return self._anthropic

    # ------------------------------------------------------------------
    # Index management
    # ------------------------------------------------------------------

    def build_index(self, force_rebuild: bool = False) -> int:
        """
        Loads knowledge base JSON, embeds each document, stores in ChromaDB.
        Skips rebuild if collection already exists (persisted on disk).

        Returns number of documents indexed.
        """
        client = self._get_client()

        existing = [c.name for c in client.list_collections()]
        if COLLECTION_NAME in existing and not force_rebuild:
            self._collection = client.get_collection(
                name=COLLECTION_NAME,
                embedding_function=self._get_embedding_fn(),
            )
            return self._collection.count()

        # Fresh build
        if COLLECTION_NAME in existing:
            client.delete_collection(COLLECTION_NAME)

        self._collection = client.create_collection(
            name=COLLECTION_NAME,
            embedding_function=self._get_embedding_fn(),
            metadata={"hnsw:space": "cosine"},
        )

        docs = self._load_kb()
        self._collection.add(
            ids=[d["id"] for d in docs],
            documents=[d["content"] for d in docs],
            metadatas=[
                {"title": d["title"], "category": d["category"]}
                for d in docs
            ],
        )
        return len(docs)

    def _get_embedding_fn(self):
        """Returns a ChromaDB-compatible sentence-transformers embedding function."""
        return embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=EMBED_MODEL
        )

    def _load_kb(self) -> list[dict]:
        with open(KB_PATH, "r") as f:
            return json.load(f)

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def retrieve(self, query: str, top_k: int = TOP_K) -> tuple[list[RetrievedChunk], int]:
        """
        Embeds the query and retrieves the top-k most similar chunks.
        Returns (chunks, latency_ms).
        """
        if self._collection is None:
            raise RuntimeError("Index not built. Call build_index() first.")

        t0 = time.monotonic()
        results = self._collection.query(
            query_texts=[query],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        latency_ms = int((time.monotonic() - t0) * 1000)

        chunks = []
        for i in range(len(results["ids"][0])):
            distance = results["distances"][0][i]
            # ChromaDB cosine distance is 1 - similarity
            similarity = round(1 - distance, 4)
            chunks.append(
                RetrievedChunk(
                    doc_id=results["ids"][0][i],
                    title=results["metadatas"][0][i]["title"],
                    category=results["metadatas"][0][i]["category"],
                    content=results["documents"][0][i],
                    similarity=similarity,
                )
            )

        return chunks, latency_ms

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> tuple[str, int]:
        """
        Sends retrieved context + query to Claude and returns the answer.
        Returns (answer, latency_ms).

        Key design decisions mirroring production RAG:
        - Context is explicitly bounded to retrieved chunks (no hallucination beyond KB)
        - System prompt enforces grounded answers + source attribution
        - Temperature is low (0) for factual consistency
        """
        context_block = "\n\n".join(
            f"[Source {i+1}: {c.title} | Category: {c.category}]\n{c.content}"
            for i, c in enumerate(chunks)
        )

        system_prompt = """You are the Tebra Clinical Knowledge Assistant — a RAG-powered tool \
that helps practice staff find accurate answers from indexed SOPs and policy documents.

Rules:
1. Answer ONLY using information from the provided source documents.
2. If the answer is not in the sources, say so clearly — do not hallucinate.
3. Be concise and direct — practice staff need quick, actionable answers.
4. Where relevant, mention which source document the information comes from.
5. Use plain language — avoid jargon unless it appears in the source."""

        user_message = f"""Context documents retrieved from the knowledge base:

{context_block}

---

Staff question: {query}

Answer based strictly on the context above:"""

        t0 = time.monotonic()
        response = self._get_anthropic().messages.create(
            model=CLAUDE_MODEL,
            max_tokens=1000,
            temperature=0,
            system=system_prompt,
            messages=[{"role": "user", "content": user_message}],
        )
        latency_ms = int((time.monotonic() - t0) * 1000)

        return response.content[0].text, latency_ms

    # ------------------------------------------------------------------
    # Full pipeline
    # ------------------------------------------------------------------

    def query(self, question: str) -> RAGResponse:
        """
        End-to-end: retrieve → generate → return structured response.
        This is the single method the Streamlit UI calls.
        """
        total_t0 = time.monotonic()

        chunks, retrieve_ms = self.retrieve(question)
        answer, generate_ms = self.generate(question, chunks)

        total_ms = int((time.monotonic() - total_t0) * 1000)

        return RAGResponse(
            answer=answer,
            chunks=chunks,
            latency_ms={
                "retrieve_ms": retrieve_ms,
                "generate_ms": generate_ms,
                "total_ms": total_ms,
            },
        )
