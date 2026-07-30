# SecondSelf — Your AI-Powered Second Brain

> Capture anything. Auto-classify. Auto-link. Visualize. Ask anything.

SecondSelf is an intelligent, personal knowledge management assistant built with Python, Groq (Llama 3), `sentence-transformers` (BGE), `vis-network`, and Streamlit. It organizes captured notes into the PARA framework (*Projects, Areas, Resources, Archives*), computes semantic vector embeddings, auto-links related concepts, and provides a RAG-powered Q&A interface with an interactive force-directed knowledge graph.

---

## 🚀 Features

- **⚡ Universal Capture (`capture.py`)**: Accepts text notes, URLs, or local file paths from CLI or UI with UUID v4 tracking and UTC timestamps.
- **🏷️ Auto-Classification (`classify.py`)**: Classifies notes into PARA categories using Groq Llama 3 with JSON mode parsing and automatic retry backoff.
- **🔗 Semantic Auto-Linking (`link.py`)**: Generates vector embeddings (`BAAI/bge-base-en-v1.5`), caches index checksums, and inserts bidirectional similarity links between related notes.
- **🕸️ Brain Graph Builder (`build_graph.py`)**: Exports node metadata and semantic edge relationships to `graph.json`.
- **🌐 Interactive Web App (`app.py`)**:
  - Force-directed interactive knowledge graph (`vis-network`) color-coded by PARA category with hover tooltips and zoom/drag controls.
  - RAG Q&A Oracle (`ask.py`) with asymmetric search, confidence ratings, source note citations, and reference passage previews.
  - Sidebar with stats, quick capture, and recent capture activity logs.

---

## 🛠️ Setup & Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/your-username/secondself.git
   cd secondself
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # Linux/macOS:
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables:**
   ```bash
   cp .env.example .env
   # Edit .env and set your GROQ_API_KEY
   ```

---

## 💻 Usage

### 1. Capture & Process Notes (CLI)
```bash
# Capture a note or URL
python capture.py "Water exists in solid, liquid, and gas forms."

# Classify unprocessed captures into wiki/
python classify.py

# Compute embeddings and auto-link related notes
python link.py

# Rebuild graph.json
python build_graph.py
```

### 2. Run the Web Application
```bash
python -m streamlit run app.py
```
Open **[http://localhost:8501](http://localhost:8501)** in your browser.

---

## 🧪 Running Unit Tests

Run the full pytest suite:
```bash
python -m pytest tests/ -v
```

---

## ⚙️ Tech Stack

- **Language:** Python 3.11+
- **LLM Engine:** Groq API (`llama-3.1-8b-instant`)
- **Embeddings:** `sentence-transformers` (`BAAI/bge-base-en-v1.5`)
- **Frontend / UI:** Streamlit & HTML/JS (`vis-network`)
- **Testing:** `pytest` & `unittest.mock`
