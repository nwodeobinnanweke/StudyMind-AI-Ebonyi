# 📚 StudyMind AI — Offline-Capable AI Study Tool
### NextGen Cohort · Education Pillar Submission

---

## 🎯 Project Overview

**StudyMind AI** is an offline-capable intelligent study assistant built for students in underserved communities who may not have reliable internet access. Students upload their own local curriculum textbooks (PDFs or text files), and the app answers their questions using only those materials — accurately, contextually, and in plain language.

---

## ✅ NextGen Submission Criteria

| Criterion | How This Project Meets It |
|---|---|
| **Pillar Alignment** | Education pillar — directly addresses access to AI tutors and study tools for underserved communities |
| **Real-World Relevance** | Millions of students lack reliable internet but own devices. This runs entirely locally. |
| **Technical Demo** | Full RAG pipeline: document loading → chunking → vector embeddings → semantic retrieval → LLM answer generation |
| **AI Integration** | Uses a local LLM (via Ollama) + sentence-transformer embeddings. 100% on-device AI. |

---

## 🏗 Architecture

```
┌─────────────────────────────────────────────────────┐
│                   STUDENT                           │
│            Asks a question in UI                    │
└──────────────────────┬──────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────┐
│              Streamlit UI  (app.py)                 │
│  • Upload textbooks  • Ask questions  • View answers│
└──────────────────────┬──────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────┐
│             RAG Engine  (rag_engine.py)             │
│                                                     │
│  1. INGEST                                          │
│     PDF/TXT → LangChain Loader → Text Splitter      │
│     → HuggingFace Embeddings → ChromaDB (local)     │
│                                                     │
│  2. RETRIEVE                                        │
│     Question → Embed → Semantic Search in ChromaDB  │
│     → Top-4 most relevant textbook chunks           │
│                                                     │
│  3. GENERATE                                        │
│     Chunks + Question → Prompt Template             │
│     → Ollama local LLM → Answer + Source citation  │
└──────────────────────────────────────────────────────┘
         ▲                            ▲
    ChromaDB                       Ollama
   (local disk)                 (local device)
```

### Why RAG?
- The LLM only answers from the student's own textbooks — no hallucination from unrelated internet data
- Works fully offline after first model download
- Textbooks are cited, so students can verify answers

---

## 🛠 Tech Stack

| Layer | Technology | Why |
|---|---|---|
| UI | Streamlit | Fast Python UI, easy to run locally |
| Orchestration | LangChain | Connects all RAG components cleanly |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` | Fast, accurate, 100% offline |
| Vector DB | ChromaDB | Lightweight, file-based, no server needed |
| LLM | Ollama (phi3 / llama3 / mistral) | Runs on laptop CPU, fully offline |
| Document Parsing | LangChain PyPDFLoader / TextLoader | Handles PDFs and plain text |

---

## 🚀 Setup & Run

### Prerequisites
- Python 3.10+
- [Ollama](https://ollama.com) installed

### Steps

```bash
# 1. Clone / download project
cd nextgen-study-tool

# 2. Install dependencies
pip install -r requirements.txt

# 3. Pull a local LLM (one-time, needs internet)
ollama pull phi3          # ~2GB, fast on CPU
# or: ollama pull mistral  # ~4GB, higher quality

# 4. Add your textbooks
#    Copy PDF or TXT files into:  study_materials/

# 5. Index the textbooks
python ingest.py

# 6. Start the app
streamlit run app.py
```

Then open http://localhost:8501 in your browser. ✅

---

## 📁 Project Structure

```
nextgen-study-tool/
├── app.py              # Streamlit UI
├── rag_engine.py       # RAG pipeline (ingest + query)
├── ingest.py           # CLI ingestion script
├── requirements.txt    # Python dependencies
├── README.md           # This file
├── study_materials/    # 📂 Put your textbooks here
└── chroma_db/          # Auto-created vector database
```

---

## 💡 How It Works (Student Perspective)

1. **Upload** your Biology / Physics / History PDF textbook
2. **Ingest** — the app reads and indexes all the content
3. **Ask** — type "Explain the nitrogen cycle" or "What is Newton's second law?"
4. **Get an answer** — sourced directly from your textbook, with the source cited

---

## 🔮 Future Improvements

- [ ] Subject-specific quiz generation
- [ ] Multilingual support (Swahili, French, Arabic)
- [ ] Highlight exactly which page the answer came from
- [ ] Voice input for accessibility
- [ ] WhatsApp bot interface for feature-phone users

---

*Built for the NextGen Cohort — Education Pillar*
*Individual submission | AI Integration ✓*
