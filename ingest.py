"""
ingest.py
CLI script to index documents from the study_materials/ folder.
Run: python ingest.py
"""

import sys
from pathlib import Path
from rag_engine import ingest_documents, DOCS_DIR


def main():
    print("=" * 55)
    print("  StudyMind AI — Document Ingestion")
    print("=" * 55)

    if not any(DOCS_DIR.glob("**/*.pdf")) and not any(DOCS_DIR.glob("**/*.txt")):
        print(f"\n⚠  No files found in {DOCS_DIR}")
        print(   "   Add PDF or TXT textbooks to that folder and re-run.\n")
        sys.exit(1)

    print(f"\n📂  Scanning: {DOCS_DIR}\n")

    def progress(i, total, name):
        pct = int((i + 1) / max(total, 1) * 100)
        bar = "█" * (pct // 5) + "░" * (20 - pct // 5)
        print(f"\r  [{bar}] {pct}%  {name[:40]:<40}", end="", flush=True)

    chunks, new_files = ingest_documents(progress_callback=progress)
    print()  # newline after progress bar

    if new_files:
        print(f"\n✅  Indexed {len(new_files)} file(s) → {chunks} chunks stored in ChromaDB")
        for f in new_files:
            print(f"    • {f}")
    else:
        print("\nℹ️   All files already up-to-date. Nothing new to index.")

    print("\n  Run the app:  streamlit run app.py\n")


if __name__ == "__main__":
    main()
