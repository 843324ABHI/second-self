# SecondSelf — Detailed Architecture Plan

> **Vision:** A self-organizing, AI-powered second brain that captures anything, auto-classifies and auto-links it, renders knowledge as a live interactive graph, and answers any question in plain English — all from your own accumulated notes.

---

## Table of Contents

1. [System Overview](#1-system-overview)
2. [High-Level Architecture](#2-high-level-architecture)
3. [Data Flow & Pipeline](#3-data-flow--pipeline)
4. [Module-by-Module Design](#4-module-by-module-design)
   - 4.1 [Capture Layer (Week 1)](#41-capture-layer--week-1)
   - 4.2 [Classify Layer (Week 2.1)](#42-classify-layer--week-21)
   - 4.3 [Link Layer (Week 2.2)](#43-link-layer--week-22)
   - 4.4 [Graph Layer (Week 3)](#44-graph-layer--week-3)
   - 4.5 [Ask/RAG Layer (Week 4.1)](#45-askrag-layer--week-41)
   - 4.6 [UI & Deployment Layer (Week 4.2)](#46-ui--deployment-layer--week-42)
5. [Repository & File Structure](#5-repository--file-structure)
6. [Data Models](#6-data-models)
7. [Technology Stack](#7-technology-stack)
8. [API & Integration Points](#8-api--integration-points)
9. [Storage Strategy](#9-storage-strategy)
10. [Security & Privacy](#10-security--privacy)
11. [Deployment Architecture](#11-deployment-architecture)
12. [Week-by-Week Milestones](#12-week-by-week-milestones)
13. [Testing Strategy](#13-testing-strategy)
14. [Future Extensibility](#14-future-extensibility)

---

## 1. System Overview

SecondSelf is a **4-layer knowledge pipeline** that transforms raw, scattered information into an intelligent, queryable knowledge graph. The system is built around a unidirectional data flow:

```
Raw Input -> Classification -> Linking -> Graph Rendering -> Natural Language Q&A
```

Each layer produces structured output consumed by the next, making the system composable and individually testable.

### Core Design Principles

| Principle | Description |
|-----------|-------------|
| **Zero Manual Effort** | AI handles classification, tagging, and linking. The user only captures. |
| **Progressive Enhancement** | Each week adds a working vertical slice on top of the previous. |
| **Local-First** | All data stays in flat files (markdown + JSON). No database required. |
| **Free-Tier Focused** | All AI models use free APIs (Groq/Llama 3) or local models (sentence-transformers). |
| **Deployable** | Final app runs as a single Streamlit app on a free hosting platform. |

---

## 2. High-Level Architecture

```
+---------------------------------------------------------------------+
|                        SecondSelf System                            |
|                                                                     |
|  +--------------+     +--------------+     +------------------+    |
|  |   CAPTURE    |---->|   CLASSIFY   |---->|      LINK        |    |
|  |  capture.py  |     |  classify.py |     |    link.py       |    |
|  |              |     |              |     |                  |    |
|  | raw/ folder  |     | Groq LLM     |     | sentence-        |    |
|  | .md files    |     | PARA method  |     | transformers     |    |
|  | timestamp+ID |     | tags+summary |     | cosine sim       |    |
|  +--------------+     +--------------+     +------------------+    |
|          |                   |                       |             |
|          v                   v                       v             |
|    raw/{id}.md         wiki/{cat}/{id}.md     [[wiki-links]]       |
|                                                  in frontmatter    |
|                                                                     |
|  +------------------------------------------------------------------+|
|  |                     GRAPH LAYER                              |   |
|  |   build_graph.py -> graph.json -> vis-network / Cyto.js     |   |
|  |   nodes (notes) + edges (links)   interactive browser UI    |   |
|  +--------------------------------------------------------------+   |
|                                                                     |
|  +------------------------------------------------------------------+|
|  |                    ORACLE LAYER (RAG)                        |   |
|  |   ask.py: embed question -> cosine search -> LLM synthesis   |   |
|  +--------------------------------------------------------------+   |
|                                                                     |
|  +------------------------------------------------------------------+|
|  |                      STREAMLIT UI                            |   |
|  |    app.py: Graph view + Search bar -> Streamlit Cloud        |   |
|  +--------------------------------------------------------------+   |
+---------------------------------------------------------------------+
```

---

## 3. Data Flow & Pipeline

### End-to-End Flow

```
User Input (text / URL / file path)
        |
        v
+-------------------------------+
|  capture.py                   |
|  * generate UUID              |
|  * attach ISO-8601 timestamp  |
|  * detect input type          |
|  * write raw/{id}.md          |
+---------------+---------------+
                |
                v
+-------------------------------+
|  classify.py                  |
|  * read raw/{id}.md           |
|  * call Groq/Llama3 API       |
|  * extract: category (PARA)   |
|             tags []           |
|             summary (1 line)  |
|  * write wiki/{cat}/{id}.md   |
|    with YAML frontmatter      |
+---------------+---------------+
                |
                v
+-------------------------------+
|  link.py                      |
|  * load all wiki/*.md         |
|  * compute embeddings         |
|    (sentence-transformers)    |
|  * save vectors -> index.pkl  |
|  * for new note: cosine sim   |
|  * if sim > threshold (0.70)  |
|    insert [[link]] in both    |
|    notes frontmatter          |
+---------------+---------------+
                |
                v
+-------------------------------+
|  build_graph.py               |
|  * parse all wiki/*.md        |
|  * build nodes[] + edges[]    |
|  * export graph.json          |
+---------------+---------------+
                |
                v
+-------------------------------+
|  app.py  (Streamlit)          |
|  +-------------------------+  |
|  |  Graph Tab              |  |
|  |  vis-network iframe     |  |
|  |  hover -> note preview  |  |
|  +-------------------------+  |
|  +-------------------------+  |
|  |  Ask Tab                |  |
|  |  ask() -> RAG answer    |  |
|  +-------------------------+  |
+-------------------------------+
                |
                v
        Streamlit Cloud
        Public URL
```

---

## 4. Module-by-Module Design

### 4.1 Capture Layer — Week 1

**File:** `capture.py`
**Purpose:** Single-command, universal capture entry point.

#### Responsibilities
- Accept three input types: **text note**, **URL**, **local file path**
- Generate a **UUID v4** as the capture ID
- Attach an **ISO-8601 UTC timestamp**
- Detect input type automatically (URL regex, file path check, else plain text)
- Serialize to **Markdown** with YAML frontmatter
- Write to `raw/{id}.md`

#### Function Signatures

```python
def capture(content: str) -> str:
    """
    Entry point. Auto-detects type, saves to raw/, returns file path.
    content: raw text, a URL, or a local file path
    returns: path to saved raw/{id}.md
    """

def _detect_type(content: str) -> Literal["note", "url", "file"]

def _build_frontmatter(id: str, timestamp: str, type: str) -> dict

def _save(frontmatter: dict, body: str, raw_dir: Path) -> Path
```

#### Output Format — `raw/{id}.md`

```markdown
---
id: "a1b2c3d4-..."
timestamp: "2026-07-30T10:00:00Z"
type: "note"          # note | url | file
source: "cli"
---

{raw content or URL or file contents here}
```

#### CLI Interface

```bash
python capture.py "My idea about neural networks"
python capture.py "https://example.com/article"
python capture.py "/path/to/document.pdf"
```

---

### 4.2 Classify Layer — Week 2.1

**File:** `classify.py`
**Purpose:** AI-powered PARA classification, tagging, and summarisation.

#### PARA Framework

| Category | Description | Examples |
|----------|-------------|---------|
| **Projects** | Active goals with deadlines | "Build SecondSelf", "Launch product" |
| **Areas** | Ongoing responsibilities | "Health", "Finance", "Learning" |
| **Resources** | Reference material | Articles, how-tos, research |
| **Archives** | Completed / inactive items | Old projects, past notes |

#### LLM Integration (Groq / Llama 3)

```
Prompt Template:
  You are an expert knowledge organizer. Given a note, return JSON:
  {
    "category": "Projects|Areas|Resources|Archives",
    "tags": ["tag1", "tag2", "tag3"],
    "summary": "One-line summary of the note"
  }
  Note: {content}
```

#### Function Signatures

```python
def classify(raw_path: Path) -> dict:
    """
    Reads raw/{id}.md, calls LLM, returns classification dict.
    """

def _call_llm(content: str) -> dict           # Groq API call
def _parse_llm_response(response: str) -> dict # JSON extraction
def _write_wiki(raw_path: Path, meta: dict) -> Path  # saves to wiki/
```

#### Output Format — `wiki/{category}/{id}.md`

```markdown
---
id: "a1b2c3d4-..."
timestamp: "2026-07-30T10:00:00Z"
type: "note"
category: "Resources"
tags: ["AI", "machine-learning", "notes-app"]
summary: "Article about neural network architectures"
links: []          # populated by link.py in Week 2.2
---

{note content}
```

#### Error Handling
- **API timeout:** retry 3x with exponential backoff
- **Invalid JSON response:** fallback to `category: "Archives"`, empty tags, truncated content as summary
- **Missing API key:** raise `EnvironmentError` with helpful message

---

### 4.3 Link Layer — Week 2.2

**File:** `link.py`
**Purpose:** Compute semantic embeddings and auto-link related notes.

#### Embedding Strategy

| Component | Choice | Rationale |
|-----------|--------|-----------|
| Model | `BAAI/bge-base-en-v1.5` (sentence-transformers) | High-accuracy, local, free, 768-dim, MTEB top-tier |
| Storage | `embeddings/index.pkl` (dict: id -> vector) | Simple, portable |
| Similarity | Cosine similarity | Standard for semantic search |
| Threshold | `0.70` (configurable) | Tune to reduce false positives |
| Note encoding | Plain text (no prefix) | BGE symmetric task — no instruction needed |
| Query encoding | Instruction-prefixed text | BGE asymmetric retrieval — improves recall |

#### Algorithm

```
1. Load all wiki/*.md into memory
2. Load existing embeddings/index.pkl (if exists)
3. For each note without a cached embedding:
   a. Compute embedding from (summary + body)
   b. Save to index.pkl
4. For each new note N:
   a. Compute cosine similarity against all other notes
   b. Select notes with similarity >= threshold
   c. Take top-K (default K=5) related notes
   d. Insert bidirectional [[link]] in both notes frontmatter `links:` list
5. Save updated index.pkl
```

#### Function Signatures

```python
def build_index(wiki_dir: Path) -> dict[str, np.ndarray]

def find_related(note_id: str, index: dict, threshold: float = 0.70, top_k: int = 5) -> list[str]

def insert_links(note_path: Path, related_ids: list[str]) -> None

def run_linking(wiki_dir: Path) -> None   # orchestrates full pass
```

#### Link Format in Frontmatter

```yaml
links:
  - id: "b2c3d4e5-..."
    title: "Related note title"
    similarity: 0.84
```

---

### 4.4 Graph Layer — Week 3

#### 4.4.1 Graph Builder — `build_graph.py`

**Purpose:** Parse all wiki notes -> build nodes/edges -> export `graph.json`.

```python
def build_nodes(wiki_dir: Path) -> list[dict]
# Returns: [{"id": "...", "label": "...", "category": "...", "summary": "...", "tags": [...]}]

def build_edges(wiki_dir: Path) -> list[dict]
# Returns: [{"from": "id1", "to": "id2", "similarity": 0.84}]

def export_graph(nodes: list, edges: list, output: Path) -> None
# Writes graph.json
```

#### `graph.json` Schema

```json
{
  "nodes": [
    {
      "id": "a1b2c3d4",
      "label": "Neural Network article",
      "category": "Resources",
      "summary": "One-line summary",
      "tags": ["AI", "ML"],
      "timestamp": "2026-07-30T10:00:00Z",
      "content_preview": "First 200 chars of note..."
    }
  ],
  "edges": [
    {
      "from": "a1b2c3d4",
      "to": "b2c3d4e5",
      "similarity": 0.84,
      "type": "semantic"
    }
  ],
  "metadata": {
    "generated_at": "2026-07-30T12:00:00Z",
    "total_nodes": 25,
    "total_edges": 47
  }
}
```

#### 4.4.2 Interactive Graph Renderer

**Technology:** `vis-network` (JavaScript library, CDN)
**Delivery:** HTML template embedded in Streamlit via `st.components.v1.html()`

**Visual Design:**

| Element | Style |
|---------|-------|
| Node color | By PARA category: Blue=Projects, Green=Areas, Yellow=Resources, Red=Archives |
| Node size | Proportional to number of connections (degree centrality) |
| Node pulse | CSS animation — active/recent nodes pulse softly |
| Edge style | Semi-transparent curved lines, thickness = similarity score |
| Hover | Tooltip popup with note summary + tags |
| Click | Opens full note content in sidebar panel |
| Layout | Force-directed (Barnes-Hut simulation) |
| Controls | Drag, zoom, pan, fit-to-screen button |

---

### 4.5 Ask/RAG Layer — Week 4.1

**File:** `ask.py`
**Purpose:** Retrieval-Augmented Generation (RAG) over your own knowledge base.

#### RAG Architecture

```
User Question
      |
      v
  Embed Question
  (same model: BAAI/bge-base-en-v1.5)
  (with BGE query instruction prefix for asymmetric retrieval)
      |
      v
  Cosine Search against embeddings/index.pkl
  -> Top-K most relevant notes (default K=5)
      |
      v
  Build Context:
  Concatenate note summaries + excerpts
  (<= 3000 tokens to fit LLM context window)
      |
      v
  LLM Prompt (Groq / Llama 3):
  "Given these notes from the user's knowledge base,
   answer the question. Cite the note IDs used.
   Notes: {context}
   Question: {question}"
      |
      v
  Structured Answer:
  {
    "answer": "...",
    "sources": ["id1", "id2"],
    "confidence": "high|medium|low"
  }
```

#### Function Signatures

```python
def ask(question: str, top_k: int = 5) -> dict:
    """
    Main public function.
    Returns {"answer": str, "sources": list[str], "confidence": str}
    """

def _embed_question(question: str) -> np.ndarray
def _retrieve_notes(q_embedding: np.ndarray, index: dict, top_k: int) -> list[dict]
def _build_context(notes: list[dict]) -> str
def _call_llm(context: str, question: str) -> dict
```

---

### 4.6 UI & Deployment Layer — Week 4.2

**File:** `app.py`
**Technology:** Streamlit

#### App Layout

```
+-----------------------------------------------------+
|  SecondSelf                          [sidebar]       |
|  Your AI-powered second brain                        |
+-----------------------------------------------------+
|  [Graph Tab]  [Ask Your Brain]                       |
|                                                      |
|  Tab 1: Brain Graph                                  |
|  +-------------------------------------------+      |
|  |  vis-network interactive graph            |      |
|  |  (full width, ~600px tall)               |      |
|  |  [Blue=Projects] [Green=Areas] legend    |      |
|  +-------------------------------------------+      |
|  Click a node -> note preview panel below            |
|                                                      |
|  Tab 2: Ask Your Brain                               |
|  +-------------------------------------------+      |
|  |  Question: [____________________________] |      |
|  |  [Ask]                                    |      |
|  |                                           |      |
|  |  Answer: .......                          |      |
|  |  Sources: [note1] [note2]                 |      |
|  +-------------------------------------------+      |
|                                                      |
|  Sidebar:                                            |
|  - Stats: X notes, Y links, Z categories            |
|  - Quick Capture input box                           |
|  - Recent captures list                              |
+-----------------------------------------------------+
```

---

## 5. Repository & File Structure

```
secondself/
|
+-- raw/                          # Week 1: raw captures
|   +-- {uuid}.md                 # one file per capture
|
+-- wiki/                         # Week 2: classified + linked notes
|   +-- Projects/
|   |   +-- {uuid}.md
|   +-- Areas/
|   |   +-- {uuid}.md
|   +-- Resources/
|   |   +-- {uuid}.md
|   +-- Archives/
|       +-- {uuid}.md
|
+-- embeddings/                   # Week 2.2: vector store
|   +-- index.pkl                 # dict[id -> np.ndarray]
|
+-- docs/                         # Project documentation
|   +-- ARCHITECTURE.md           # <- this file
|   +-- API.md                    # Module API reference
|
+-- tests/                        # Test suite
|   +-- test_capture.py
|   +-- test_classify.py
|   +-- test_link.py
|   +-- test_graph.py
|   +-- test_ask.py
|
+-- templates/                    # HTML templates for graph
|   +-- graph.html                # vis-network embed template
|
+-- capture.py                    # Week 1
+-- classify.py                   # Week 2.1
+-- link.py                       # Week 2.2
+-- build_graph.py                # Week 3.1
+-- graph.json                    # Week 3: exported graph data
+-- ask.py                        # Week 4.1
+-- app.py                        # Week 4.2: Streamlit UI
|
+-- config.py                     # Central config (paths, thresholds, API keys)
+-- requirements.txt              # Python dependencies
+-- .env.example                  # Template for secrets
+-- .gitignore                    # Exclude .env, embeddings/, raw/, __pycache__
+-- README.md                     # Setup + usage instructions
```

---

## 6. Data Models

### 6.1 Raw Capture (`raw/{id}.md`)

```yaml
# Frontmatter
id: str                   # UUID v4
timestamp: str            # ISO-8601 UTC
type: "note" | "url" | "file"
source: "cli" | "ui"      # how it was captured
```

### 6.2 Wiki Note (`wiki/{cat}/{id}.md`)

```yaml
# Frontmatter
id: str
timestamp: str
type: str
category: "Projects" | "Areas" | "Resources" | "Archives"
tags: list[str]
summary: str              # 1-line AI-generated summary
links:                    # auto-populated by link.py
  - id: str
    title: str
    similarity: float
```

### 6.3 Embedding Index (`embeddings/index.pkl`)

```python
{
  "a1b2c3d4": np.ndarray(shape=(768,), dtype=float32),  # BGE-base-en-v1.5
  ...
}
```

### 6.4 Graph JSON (`graph.json`)

```python
{
  "nodes": list[NodeDict],   # see section 4.4
  "edges": list[EdgeDict],
  "metadata": dict
}
```

---

## 7. Technology Stack

| Layer | Technology | Version | Rationale |
|-------|-----------|---------|-----------|
| Language | Python | 3.11+ | Ecosystem for AI/ML |
| LLM API | Groq (Llama 3) | latest | Fast, free tier, JSON mode |
| Embeddings | sentence-transformers | 3.x | BGE model support, local, free |
| Embedding model | `BAAI/bge-base-en-v1.5` | -- | 768-dim, MTEB top-tier, asymmetric retrieval |
| Graph viz | vis-network | 9.x | Force-directed, feature-rich |
| UI framework | Streamlit | 1.35+ | Fastest path to deployable app |
| Markdown | Python-Markdown / frontmatter | -- | Note format |
| Serialization | PyYAML | -- | YAML frontmatter |
| HTTP client | httpx / requests | -- | Groq API calls |
| Testing | pytest | 8.x | Standard test framework |
| Deployment | Streamlit Cloud | -- | Free, GitHub-integrated |
| Env management | python-dotenv | -- | API key management |

---

## 8. API & Integration Points

### 8.1 Groq API (LLM)

- **Endpoint:** `https://api.groq.com/openai/v1/chat/completions`
- **Auth:** `GROQ_API_KEY` in `.env`
- **Model:** `llama3-8b-8192` (free tier)
- **Response format:** JSON mode (`response_format: { type: "json_object" }`)
- **Rate limits:** 30 req/min on free tier -> add `time.sleep(2)` between batch calls
- **Retry strategy:** 3 attempts, exponential backoff (1s, 2s, 4s)

### 8.2 Sentence Transformers (Local)

- **Model download:** Auto on first run (~440 MB for bge-base; use `bge-small-en-v1.5` at ~130 MB for faster startup)
- **Inference:** CPU by default; GPU if `CUDA_AVAILABLE` (recommended for 768-dim vectors)
- **Batching:** Process 32 notes at a time for efficiency
- **Note encoding:** plain text — BGE symmetric similarity, no instruction prefix
- **Query encoding:** prepend `"Represent this sentence for searching relevant passages: "` for asymmetric retrieval in `ask.py`

### 8.3 Streamlit Component Bridge

- Graph rendered via `st.components.v1.html()` (HTML + JS iframe)
- Bidirectional communication via `streamlit-javascript` or query params for node click events

---

## 9. Storage Strategy

### Why Flat Files (No Database)?

| Concern | Flat File Approach |
|---------|-------------------|
| Simplicity | No setup, no migrations |
| Portability | Sync with Git, Dropbox, iCloud |
| Human-readable | Edit notes with any text editor |
| Versioning | Git tracks every change naturally |
| Search | grep, ripgrep, or Python glob |

### File Naming Convention

```
{uuid4} -> a1b2c3d4-e5f6-7890-abcd-ef1234567890
```

### Embedding Cache Strategy

- Pickle file is a simple dictionary
- On each `link.py` run: only re-embed notes whose content has changed (checksum comparison)
- Full re-index trigger: `python link.py --reindex`

---

## 10. Security & Privacy

| Risk | Mitigation |
|------|-----------|
| API key exposure | Store in `.env`, add `.env` to `.gitignore` |
| Sensitive note content | Never commit `raw/` or `wiki/` to public repo |
| LLM data privacy | Groq processes your content -- use local LLM (Ollama) for sensitive data |
| Public deployment | Streamlit Cloud is public -- add optional `st.secrets` password gate |

### `.gitignore` Essentials

```gitignore
.env
raw/
wiki/
embeddings/
graph.json
__pycache__/
*.pyc
```

---

## 11. Deployment Architecture

### Local Development

```bash
python capture.py "My note"       # capture
python classify.py                 # classify all new raw/
python link.py                     # embed + auto-link
python build_graph.py              # build graph.json
streamlit run app.py               # launch UI at localhost:8501
```

### Streamlit Cloud Deployment

```
GitHub Repo (main branch)
        |
        v
Streamlit Cloud (auto-deploy on push)
        |
        v
https://{username}-secondself.streamlit.app
```

**Deployment Checklist:**
- [ ] `requirements.txt` is complete
- [ ] `GROQ_API_KEY` added to Streamlit Cloud secrets
- [ ] `graph.json` committed (generated before deploy)
- [ ] `wiki/` folder with notes committed (if sharing publicly)
- [ ] `app.py` is the entry point

### Alternative: HuggingFace Spaces

```
HF Spaces -> Streamlit SDK -> app.py
Secrets: HF_GROQ_API_KEY via HF Spaces settings
```

---

## 12. Week-by-Week Milestones

### Week 1 — The Archivist

| # | Task | Output |
|---|------|--------|
| 1 | Scaffold repo + `requirements.txt` | Project skeleton |
| 2 | Implement `capture.py` with type detection | CLI script |
| 3 | Handle text, URL, file inputs | 3 input modes |
| 4 | Write `test_capture.py` | Passing tests |
| 5 | Capture 10+ real personal notes | Populated `raw/` |

**Acceptance Gate:** `python capture.py "test"` -> `raw/{id}.md` with timestamp + UUID

---

### Week 2 — The Librarian

| # | Task | Output |
|---|------|--------|
| 1 | Implement `classify.py` + Groq integration | PARA classification |
| 2 | Run classify on all `raw/` captures | Populated `wiki/` |
| 3 | Implement `link.py` + embedding index | `embeddings/index.pkl` |
| 4 | Auto-link run on wiki notes | `[[links]]` in frontmatter |
| 5 | Capture + classify 15+ real items | Full wiki with links |

**Acceptance Gate:** Raw note -> PARA category + tags + auto-links in `wiki/`

---

### Week 3 — The Cartographer

| # | Task | Output |
|---|------|--------|
| 1 | Implement `build_graph.py` | `graph.json` |
| 2 | Create `templates/graph.html` with vis-network | Standalone graph HTML |
| 3 | Embed graph in Streamlit via `st.components.v1.html()` | Graph tab in app |
| 4 | Add hover, drag, zoom, node-click preview | Full interactivity |
| 5 | Color-code nodes by PARA category | Visual polish |

**Acceptance Gate:** `graph.json` renders as interactive force-directed graph with hover

---

### Week 4 — The Oracle

| # | Task | Output |
|---|------|--------|
| 1 | Implement `ask.py` RAG pipeline | `ask()` function |
| 2 | Test `ask()` on real questions about your notes | Verified answers |
| 3 | Wire ask + graph into `app.py` | Full Streamlit app |
| 4 | Add sidebar: stats + quick capture | Complete UI |
| 5 | Deploy to Streamlit Cloud | Public URL |

**Acceptance Gate:** Live URL with graph + ask-anything, answering from real notes

---

## 13. Testing Strategy

### Unit Tests (pytest)

```
tests/
+-- test_capture.py     # ID generation, timestamp format, type detection
+-- test_classify.py    # LLM mock, PARA category validation, JSON parsing
+-- test_link.py        # Embedding shape, cosine similarity, threshold logic
+-- test_graph.py       # JSON schema, node/edge counts, bidirectional edges
+-- test_ask.py         # RAG retrieval quality, answer format
```

### Integration Tests

```bash
# Full pipeline smoke test
python capture.py "test note about machine learning"
python classify.py --file raw/latest.md
python link.py
python build_graph.py
python -c "from ask import ask; print(ask('What do I know about ML?'))"
```

### Real-Data Validation (not unit tests)

- Run on 10+ real captures -- verify no crashes
- Manually verify 3 classification results are correct PARA category
- Manually verify 2 auto-links are semantically meaningful
- Visually inspect graph renders correctly in browser

---

## 14. Future Extensibility

| Feature | Approach |
|---------|---------|
| **Browser extension capture** | POST to a local Flask micro-server, calls `capture.py` |
| **Multi-format ingestion** | Add `ingestion/` plugins: PDF (PyMuPDF), EPUB, Twitter/X |
| **Local LLM** | Replace Groq with Ollama (`llama3` local) for full privacy |
| **Vector DB upgrade** | Replace `.pkl` with ChromaDB or Qdrant for scale (10k+ notes) |
| **Full-text search** | Add Whoosh or SQLite FTS5 index alongside embeddings |
| **Spaced repetition** | Track note review dates, surface forgotten notes |
| **Mobile quick capture** | Shortcut app or Siri integration via local API |
| **Collaboration** | Multi-user wiki with Git as the sync layer |
| **Note editor** | In-app markdown editor (streamlit-ace component) |

---

## Appendix: `config.py` — Central Configuration

```python
# config.py
from pathlib import Path
from dotenv import load_dotenv
import os

load_dotenv()

# Paths
BASE_DIR      = Path(__file__).parent
RAW_DIR       = BASE_DIR / "raw"
WIKI_DIR      = BASE_DIR / "wiki"
EMBED_DIR     = BASE_DIR / "embeddings"
GRAPH_PATH    = BASE_DIR / "graph.json"

# AI / LLM
GROQ_API_KEY  = os.getenv("GROQ_API_KEY")
GROQ_MODEL    = "llama3-8b-8192"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"

# Embeddings
# bge-base-en-v1.5: 768-dim, best accuracy (~440 MB)
# bge-small-en-v1.5: 384-dim, faster startup (~130 MB)
EMBED_MODEL        = "BAAI/bge-base-en-v1.5"
EMBED_INDEX        = EMBED_DIR / "index.pkl"
BGE_QUERY_INSTR    = "Represent this sentence for searching relevant passages: "

# Linking
LINK_THRESHOLD = 0.70   # cosine similarity cutoff
LINK_TOP_K     = 5      # max related notes per note

# RAG
RAG_TOP_K      = 5      # notes retrieved per question
RAG_MAX_TOKENS = 3000   # max context tokens for LLM

# PARA categories
PARA_CATEGORIES = ["Projects", "Areas", "Resources", "Archives"]
```

---

*Generated: 2026-07-30 | SecondSelf Architecture v1.0*
