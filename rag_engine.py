"""
rag_engine.py
Core RAG (Retrieval-Augmented Generation) pipeline.
Handles: document ingestion, embedding, vector storage, and Q&A retrieval.
"""

import os
import json
from pathlib import Path
from typing import Optional

from langchain_community.document_loaders import PyPDFLoader, TextLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_classic.chains import RetrievalQA
from langchain_community.llms import Ollama
from langchain_core.prompts import PromptTemplate


# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR      = Path(__file__).parent
DOCS_DIR      = BASE_DIR / "study_materials"
CHROMA_DIR    = BASE_DIR / "chroma_db"
META_FILE     = BASE_DIR / "ingested_files.json"

DOCS_DIR.mkdir(exist_ok=True)
CHROMA_DIR.mkdir(exist_ok=True)


# ── Embedding model (runs 100% locally / offline) ─────────────────────────────
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def get_embeddings() -> HuggingFaceEmbeddings:
    """Load the local sentence-transformer embedding model."""
    return HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def get_vectorstore() -> Chroma:
    """Return (or create) the persistent ChromaDB vector store."""
    return Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=get_embeddings(),
        collection_name="study_materials",
    )


# ── Document ingestion ─────────────────────────────────────────────────────────

def load_ingested_registry() -> dict:
    if META_FILE.exists():
        with open(META_FILE) as f:
            return json.load(f)
    return {}


def save_ingested_registry(registry: dict):
    with open(META_FILE, "w") as f:
        json.dump(registry, f, indent=2)


def ingest_documents(progress_callback=None) -> tuple[int, list[str]]:
    """
    Scan DOCS_DIR for PDFs and TXT files, chunk them, and upsert into ChromaDB.
    Returns (total_chunks_added, list_of_new_files).
    """
    registry    = load_ingested_registry()
    vectorstore = get_vectorstore()
    splitter    = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)

    new_files   = []
    total_chunks = 0

    all_files = list(DOCS_DIR.glob("**/*.pdf")) + list(DOCS_DIR.glob("**/*.txt"))

    for i, filepath in enumerate(all_files):
        key = str(filepath)
        mtime = filepath.stat().st_mtime

        # Skip already-ingested, unchanged files
        if registry.get(key) == mtime:
            continue

        if progress_callback:
            progress_callback(i, len(all_files), filepath.name)

        # Load
        if filepath.suffix == ".pdf":
            loader = PyPDFLoader(str(filepath))
        else:
            loader = TextLoader(str(filepath), encoding="utf-8")

        docs   = loader.load()
        chunks = splitter.split_documents(docs)

        # Tag metadata
        for chunk in chunks:
            chunk.metadata["source_file"] = filepath.name

        vectorstore.add_documents(chunks)
        registry[key] = mtime
        new_files.append(filepath.name)
        total_chunks += len(chunks)

    if new_files:
        vectorstore.persist()
        save_ingested_registry(registry)

    return total_chunks, new_files


def list_ingested_sources() -> list[str]:
    """Return unique source file names stored in the vector DB."""
    registry = load_ingested_registry()
    return [Path(k).name for k in registry.keys()]


# ── Prompt template ────────────────────────────────────────────────────────────

QA_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a helpful and encouraging study assistant for students.
Use ONLY the context below (which comes from the student's own textbooks) to answer.
If the context does not contain the answer, say: "I couldn't find that in your uploaded materials. Try adding more textbooks!"

Keep answers clear, concise, and student-friendly. Use bullet points when listing steps or key facts.

Context:
{context}

Student's Question:
{question}

Answer:""",
)


# ── Q&A pipeline ───────────────────────────────────────────────────────────────

def build_qa_chain(model_name: str = "phi3") -> Optional[RetrievalQA]:
    """
    Build a RetrievalQA chain using a locally-running Ollama LLM.
    Recommended models: phi3 (small/fast), llama3, mistral.
    """
    try:
        llm = Ollama(model=model_name, temperature=0.2)
        vectorstore = get_vectorstore()
        retriever   = vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 4},
        )
        chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True,
            chain_type_kwargs={"prompt": QA_PROMPT},
        )
        return chain
    except Exception as e:
        raise RuntimeError(f"Could not connect to Ollama: {e}")


def ask(question: str, chain: RetrievalQA) -> dict:
    """
    Run a question through the RAG chain.
    Returns {"answer": str, "sources": list[str]}.
    """
    result  = chain.invoke({"query": question})
    sources = list({
        doc.metadata.get("source_file", "Unknown")
        for doc in result.get("source_documents", [])
    })
    return {"answer": result["result"], "sources": sources}
