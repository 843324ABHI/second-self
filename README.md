# 🧠 Second Brain

A personal, self-organizing knowledge management system that automatically ingests, classifies, links, and synthesizes your scattered information using AI.

---

## Architecture

```
User Input (note / URL / file)
        │
        ▼
  [capture.py]  ──▶  raw/          ← Phase 1: Ingestion Layer
        │
        ▼
  [classify.py] ──▶  wiki/         ← Phase 2: Processing Engine (PARA + LLM)
  [link.py]     ──▶  wiki/ (links)
        │
        ▼
  [build_graph.py] ──▶ graph.json  ← Phase 3: Graph Layer
        │
        ▼
  [app.py + ask.py]               ← Phase 4: Streamlit UI + RAG Q&A
```

---

## Quick Start

### 1. Clone & Setup

```bash
git clone <repo-url>
cd "SECOND BRAIN"

# Create virtual environment
python -m venv .venv

# Activate (Windows PowerShell)
.\.venv\Scripts\Activate.ps1

# Activate (macOS/Linux)
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
copy .env.example .env
# Edit .env and add your GROQ_API_KEY
```

### 3. Capture Knowledge

```bash
# Capture a text note
python src/capture.py note "Your idea or insight here"

# Capture a URL (fetches title + content)
python src/capture.py url "https://example.com/article"

# Capture a file (.txt, .md, .pdf)
python src/capture.py file "path/to/document.pdf"
```

Captured entries are saved as markdown files in the `raw/` directory with UUID and timestamp metadata.

### 4. Process and Organize (Phase 2)

After capturing raw notes, process and organize them:

```bash
# 1. Run LLM Auto-Classification (PARA + tags + summary)
python src/classify.py

# 2. Run Semantic Auto-linking (generates bidirectional links)
python src/link.py

# 3. Search notes semantically in natural language
python src/search.py "Tell me about Zettelkasten note taking method"
```

---

## Project Structure

```
SECOND BRAIN/
├── raw/                  # Raw captured entries (unprocessed)
├── wiki/                 # Processed & classified notes (PARA structure)
├── src/
│   ├── capture.py        # Phase 1: Ingestion CLI
│   ├── classify.py       # Phase 2.1: LLM-powered auto-classification
│   ├── link.py           # Phase 2.2: Semantic auto-linking
│   ├── search.py         # Phase 2.2+: Semantic search utility
│   ├── build_graph.py    # Phase 3: Knowledge graph builder
│   ├── ask.py            # Phase 4: RAG query engine
│   └── app.py            # Phase 4: Streamlit UI
├── docs/
│   ├── architecture_plan.md
│   └── phase_wise_implementation_plan.md
├── .env.example
├── requirements.txt
└── README.md
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.14+ (Windows) |
| CLI | Click + Rich |
| LLM | Groq API (Llama 3.1) |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) / TF-IDF |
| UI | Streamlit |
| Graph Viz | streamlit-agraph |

---

## Phases

| Phase | Status | Description |
|---|---|---|
| 1 | ✅ Done | Ingestion Layer — `capture.py` |
| 2 | ✅ Done | Processing Engine — `classify.py`, `link.py`, `search.py` |
| 3 | ⏳ Planned | Graph Layer — `build_graph.py` |
| 4 | ⏳ Planned | UI & RAG — `app.py`, `ask.py` |
