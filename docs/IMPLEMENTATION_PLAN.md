# SecondSelf — Detailed Implementation Plan


> **Purpose:** Translates `ARCHITECTURE.md` into a precise build plan with
> exact file skeletons, commands, acceptance tests, and a week-by-week schedule.

---

## Quick Reference

| Week | Theme | Core Files | Badge |
|------|-------|------------|-------|
| 1 | The Archivist | `config.py`, `capture.py`, `tests/test_capture.py` | Archivist |
| 2 | The Librarian | `classify.py`, `link.py`, `tests/test_classify.py`, `tests/test_link.py` | Librarian |
| 3 | The Cartographer | `build_graph.py`, `templates/graph.html`, `app.py` (graph tab) | Cartographer |
| 4 | The Oracle | `ask.py`, `app.py` (full), deploy | Oracle |

---

## Phase 0 — Project Bootstrap

### 0.1 Create Folder Structure

```powershell
$dirs = @(
  "raw","wiki\Projects","wiki\Areas","wiki\Resources","wiki\Archives",
  "embeddings","docs","tests","templates"
)
foreach ($d in $dirs) { New-Item -ItemType Directory -Force -Path $d }
```

### 0.2 `requirements.txt`

```
# --- Core ---
python-frontmatter==1.1.0
pyyaml==6.0.2
python-dotenv==1.0.1

# --- LLM / AI ---
groq==0.9.0
sentence-transformers==3.0.1
numpy==1.26.4

# --- UI ---
streamlit==1.35.0

# --- Testing ---
pytest==8.2.2
pytest-mock==3.14.0

# --- Utilities ---
httpx==0.27.0
rich==13.7.1
```

### 0.3 `.env.example`

```
GROQ_API_KEY=your_groq_api_key_here
```

### 0.4 `.gitignore`

```
.env
raw/
wiki/
embeddings/
graph.json
__pycache__/
*.pyc
.venv/
```

### 0.5 `config.py`

```python
# config.py — single source of truth for all constants
from pathlib import Path
from dotenv import load_dotenv
import os

load_dotenv()

BASE_DIR    = Path(__file__).parent
RAW_DIR     = BASE_DIR / 'raw'
WIKI_DIR    = BASE_DIR / 'wiki'
EMBED_DIR   = BASE_DIR / 'embeddings'
GRAPH_PATH  = BASE_DIR / 'graph.json'
TMPL_DIR    = BASE_DIR / 'templates'

GROQ_API_KEY  = os.getenv('GROQ_API_KEY')
GROQ_MODEL    = 'llama-3.1-8b-instant'
GROQ_BASE_URL = 'https://api.groq.com/openai/v1'

# bge-base-en-v1.5: 768-dim, best accuracy (~440 MB)
# bge-small-en-v1.5: 384-dim, faster startup (~130 MB)
EMBED_MODEL    = 'BAAI/bge-base-en-v1.5'
EMBED_INDEX    = EMBED_DIR / 'index.pkl'
BGE_QUERY_INSTR = 'Represent this sentence for searching relevant passages: '
LINK_THRESHOLD = 0.70
LINK_TOP_K     = 5
RAG_TOP_K      = 5
RAG_MAX_TOKENS = 3000

PARA_CATEGORIES = ['Projects', 'Areas', 'Resources', 'Archives']

for _dir in [RAW_DIR, WIKI_DIR, EMBED_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)
for _cat in PARA_CATEGORIES:
    (WIKI_DIR / _cat).mkdir(parents=True, exist_ok=True)
```

### 0.6 Verify Environment

```bash
python --version          # must be >= 3.11
pip install -r requirements.txt
python -c "import groq, sentence_transformers, streamlit; print('All OK')"
```

---

## Week 1 — The Archivist: Capture Everything, Lose Nothing

**Goal:** One command captures any note / URL / file into `raw/` with a UUID and ISO-8601 timestamp.

---

### Step 1.1 — Implement `capture.py`

```python
# capture.py
import sys, re, uuid
from datetime import datetime, timezone
from pathlib import Path
import frontmatter
from config import RAW_DIR

_URL_RE = re.compile(r'^https?://\S+$')

def _detect_type(content: str) -> str:
    if _URL_RE.match(content.strip()): return 'url'
    p = Path(content.strip())
    if p.exists() and p.is_file(): return 'file'
    return 'note'

def _build_body(content: str, input_type: str) -> str:
    if input_type == 'url': return f'URL: {content.strip()}\n'
    if input_type == 'file':
        try: return Path(content.strip()).read_text(encoding='utf-8', errors='replace')
        except Exception as e: return f'[File could not be read: {e}]\n'
    return content

def capture(content: str, source: str = 'cli') -> Path:
    capture_id = str(uuid.uuid4())
    timestamp  = datetime.now(timezone.utc).isoformat()
    itype      = _detect_type(content)
    body       = _build_body(content, itype)
    meta       = {'id': capture_id, 'timestamp': timestamp, 'type': itype, 'source': source}
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    post       = frontmatter.Post(body, **meta)
    out        = RAW_DIR / f'{capture_id}.md'
    out.write_text(frontmatter.dumps(post), encoding='utf-8')
    return out

if __name__ == '__main__':
    if len(sys.argv) < 2: print('Usage: python capture.py <note|url|filepath>'); sys.exit(1)
    saved = capture(' '.join(sys.argv[1:]))
    print(f'[OK] Captured -> {saved}')
```

**Key implementation notes:**
- `_detect_type` checks URL regex first, then `Path.is_file()`, else plain note
- UUID v4 guarantees global uniqueness of capture IDs
- `python-frontmatter` handles YAML header + markdown body serialization

---

### Step 1.2 — Implement `tests/test_capture.py`

```python
# tests/test_capture.py
import re, uuid
from pathlib import Path
import frontmatter, pytest
from capture import capture, _detect_type

def test_detect_url():
    assert _detect_type('https://example.com') == 'url'

def test_detect_note():
    assert _detect_type('Just a plain text note') == 'note'

def test_detect_file(tmp_path):
    f = tmp_path / 'test.txt'; f.write_text('hello')
    assert _detect_type(str(f)) == 'file'

def test_capture_creates_file(tmp_path, monkeypatch):
    monkeypatch.setattr('capture.RAW_DIR', tmp_path)
    assert capture('test note').exists()

def test_capture_valid_uuid(tmp_path, monkeypatch):
    monkeypatch.setattr('capture.RAW_DIR', tmp_path)
    post = frontmatter.load(str(capture('uuid test')))
    uuid.UUID(post['id'])  # raises ValueError if invalid

def test_capture_has_timestamp(tmp_path, monkeypatch):
    monkeypatch.setattr('capture.RAW_DIR', tmp_path)
    post = frontmatter.load(str(capture('ts test')))
    assert re.match(r'\d{4}-\d{2}-\d{2}T', post['timestamp'])

def test_capture_url_type(tmp_path, monkeypatch):
    monkeypatch.setattr('capture.RAW_DIR', tmp_path)
    post = frontmatter.load(str(capture('https://example.com')))
    assert post['type'] == 'url'

def test_capture_note_type(tmp_path, monkeypatch):
    monkeypatch.setattr('capture.RAW_DIR', tmp_path)
    assert frontmatter.load(str(capture('plain text')))['type'] == 'note'

def test_capture_body_content(tmp_path, monkeypatch):
    monkeypatch.setattr('capture.RAW_DIR', tmp_path)
    assert 'unique12345' in capture('unique12345').read_text(encoding='utf-8')
```

### Step 1.3 — Run Tests

```bash
pytest tests/test_capture.py -v
# Expected: 9 tests pass
```

### Step 1.4 — Capture 10+ Real Items

```bash
python capture.py "Your first real idea or thought"
python capture.py "https://a-real-article-you-read.com"
python capture.py "Another personal note from memory"
# Repeat for 10+ items from your actual life
```

### Week 1 Acceptance Gate

| Check | Command | Expected |
|-------|---------|----------|
| Creates file | `python capture.py "test"` | `raw/{uuid}.md` exists |
| Valid UUID | Read frontmatter id field | Parses as UUID v4 |
| ISO-8601 timestamp | Read frontmatter timestamp | Matches `\d{4}-\d{2}-\d{2}T...` |
| URL type | `python capture.py "https://x.com"` | `type: url` |
| Tests pass | `pytest tests/test_capture.py -v` | 9 passed, 0 failed |
| 10+ captures | `ls raw/` | 10+ `.md` files |

---

## Week 2 — The Librarian: Teach AI to Organize For You

**Goal:** Auto-classify every raw capture into PARA with tags + summary, then auto-link semantically similar notes.

---

### Step 2.1 — Implement `classify.py`

#### Key design decisions
- Uses Groq `response_format: json_object` mode to get valid JSON every time
- Exponential backoff retry (1s → 2s → 4s) handles transient API failures
- Fallback to `Archives` ensures the pipeline never crashes on bad LLM output
- `time.sleep(2)` respects Groq free-tier rate limit of 30 req/min

#### LLM System Prompt

```
You are an expert knowledge organizer using the PARA method.
Given a note, return ONLY valid JSON with these exact keys:
{
  "category": "Projects|Areas|Resources|Archives",
  "tags": ["tag1", "tag2", "tag3"],
  "summary": "One-line summary (max 120 chars)"
}
Rules:
- Projects: active work with a goal or deadline
- Areas: ongoing responsibilities (health, finance, learning)
- Resources: reference material, articles, how-tos
- Archives: completed, inactive, or miscellaneous
- tags: 2-5 lowercase, hyphenated keywords
```

#### Key Functions

```python
def classify(raw_path: Path) -> Path:
    # Read raw note -> call LLM -> write wiki file -> return wiki path

def classify_all(raw_dir, wiki_dir) -> list[Path]:
    # Find all raw notes not yet in wiki -> classify each with rate limiting

def _call_llm(content: str, retries=3) -> dict:
    # Groq API call with retry + exponential backoff
    # Falls back to _fallback_classification on all failures

def _parse_llm_response(raw: str) -> dict:
    # Parse JSON -> validate category against PARA list -> sanitize tags

def _write_wiki(raw_path: Path, meta: dict) -> Path:
    # Merge classification into frontmatter -> write to wiki/{cat}/{id}.md
```

#### Output Format — `wiki/{category}/{id}.md`

```yaml
---
id: "a1b2c3d4-..."
timestamp: "2026-07-30T10:00:00Z"
type: note
category: Resources
tags:
  - ai
  - machine-learning
summary: Article about neural network architectures
links: []
---

{original note content}
```

#### Error Handling Strategy

| Failure | Behaviour |
|---------|-----------|
| API timeout | Retry 3x with 1s/2s/4s backoff |
| Invalid JSON | `_parse_llm_response` extracts JSON via regex fallback |
| Invalid category | Default to `Archives` |
| Missing API key | Raise `EnvironmentError` with helpful message |
| Network error | `_fallback_classification` returns safe defaults |

---

### Step 2.2 — Implement `link.py`

#### Embedding Pipeline

| Step | What Happens |
|------|-------------|
| 1 | Load `BAAI/bge-base-en-v1.5` model (auto-downloaded on first run, ~440 MB; use `bge-small-en-v1.5` at ~130 MB for faster startup) |
| 2 | Load `embeddings/index.pkl` if it exists |
| 3 | For each note: compute MD5 checksum of `summary + body` |
| 4 | Skip if checksum matches cached entry (incremental) |
| 5 | Encode new notes **as plain text** (BGE symmetric task — no instruction prefix) in batches of 32 |
| 6 | Save updated index to `embeddings/index.pkl` |
| 7 | For each note: find top-K similar notes above 0.70 threshold |
| 8 | Insert bidirectional links in both notes' frontmatter |

#### Key Functions

```python
def build_index(wiki_dir, force=False) -> dict:
    # {note_id: {'vector': np.ndarray, 'checksum': str, 'title': str}}

def find_related(note_id, index, threshold=0.70, top_k=5) -> list[dict]:
    # Returns [{'id': str, 'title': str, 'similarity': float}]

def insert_links(note_path, related) -> None:
    # Merge into frontmatter links list, avoid duplicates

def run_linking(wiki_dir, force=False) -> None:
    # Full pass: build_index -> find_related -> insert_links (bidirectional)
```

#### Link Entry Format in Frontmatter

```yaml
links:
  - id: "b2c3d4e5-..."
    title: Related note title
    similarity: 0.84
```

---

### Step 2.3 — `tests/test_classify.py`

```python
# tests/test_classify.py
import pytest
from unittest.mock import patch
import frontmatter
from classify import _parse_llm_response, _fallback_classification, classify

def test_parse_valid_json():
    raw = '{"category": "Resources", "tags": ["ai"], "summary": "An AI note"}'
    r = _parse_llm_response(raw)
    assert r['category'] == 'Resources'

def test_parse_invalid_category():
    raw = '{"category": "Bogus", "tags": [], "summary": "test"}'
    assert _parse_llm_response(raw)['category'] == 'Archives'

def test_parse_malformed_json():
    assert _parse_llm_response('not json')['category'] == 'Archives'

def test_fallback():
    r = _fallback_classification('some content')
    assert r['category'] == 'Archives'
    assert isinstance(r['tags'], list)

def test_classify_writes_wiki(tmp_path, monkeypatch):
    raw_dir = tmp_path / 'raw'; wiki_dir = tmp_path / 'wiki'
    raw_dir.mkdir(); wiki_dir.mkdir()
    post = frontmatter.Post('content', id='tid',
                           timestamp='2026-01-01T00:00:00Z', type='note', source='cli')
    raw_file = raw_dir / 'tid.md'
    raw_file.write_text(frontmatter.dumps(post))
    monkeypatch.setattr('classify.RAW_DIR', raw_dir)
    monkeypatch.setattr('classify.WIKI_DIR', wiki_dir)
    mock_meta = {'category': 'Resources', 'tags': ['test'], 'summary': 'A test'}
    with patch('classify._call_llm', return_value=mock_meta):
        result = classify(raw_file)
    assert result.exists()
    wp = frontmatter.load(str(result))
    assert wp['category'] == 'Resources'
    assert wp['links'] == []
```

### Step 2.4 — `tests/test_link.py`

```python
# tests/test_link.py
import numpy as np
import pytest
from link import _cosine, find_related

def test_cosine_identical():
    v = np.array([1.0, 0.0])
    assert _cosine(v, v) == pytest.approx(1.0)

def test_cosine_orthogonal():
    assert _cosine(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == pytest.approx(0.0)

def test_cosine_zero_vector():
    assert _cosine(np.array([0.0, 0.0]), np.array([1.0, 0.0])) == 0.0

def test_find_related_threshold():
    index = {
        'a': {'vector': np.array([1.0, 0.0]), 'title': 'A'},
        'b': {'vector': np.array([0.99, 0.1]), 'title': 'B'},
        'c': {'vector': np.array([0.0, 1.0]), 'title': 'C'},
    }
    related = find_related('a', index, threshold=0.70)
    ids = [r['id'] for r in related]
    assert 'b' in ids and 'c' not in ids

def test_find_related_excludes_self():
    index = {'a': {'vector': np.array([1.0, 0.0]), 'title': 'A'}}
    assert all(r['id'] != 'a' for r in find_related('a', index, threshold=0.0))
```

### Step 2.5 — Run Week 2 Pipeline

```bash
python classify.py
python link.py
pytest tests/test_classify.py tests/test_link.py -v
```

### Week 2 Acceptance Gate

| Check | Expected |
|-------|----------|
| `python classify.py` completes | Notes appear in `wiki/{cat}/` |
| Each wiki note has metadata | `category`, `tags`, `summary`, `links: []` |
| `python link.py` completes | `links:` populated for related notes |
| `embeddings/index.pkl` exists | File present in `embeddings/` |
| All tests pass | `pytest tests/ -v` — zero failures |
| 15+ real items processed | `wiki/**/*.md` count >= 15 |

---

## Week 3 — The Cartographer: Visualize the Brain

**Goal:** Convert the wiki into an interactive, force-directed knowledge graph with hover, drag, and zoom.

---

### Step 3.1 — Implement `build_graph.py`

```python
# build_graph.py
import json
from datetime import datetime, timezone
from pathlib import Path
import frontmatter
from config import WIKI_DIR, GRAPH_PATH

def build_nodes(wiki_dir=WIKI_DIR) -> list[dict]:
    nodes = []
    for note_path in wiki_dir.rglob('*.md'):
        post = frontmatter.load(str(note_path))
        nodes.append({
            'id':              post.get('id', note_path.stem),
            'label':           post.get('summary', note_path.stem)[:50],
            'category':        post.get('category', 'Archives'),
            'tags':            post.get('tags', []),
            'timestamp':       post.get('timestamp', ''),
            'content_preview': (post.content or '')[:200].replace('\n', ' '),
        })
    return nodes

def build_edges(wiki_dir=WIKI_DIR) -> list[dict]:
    seen, edges = set(), []
    for note_path in wiki_dir.rglob('*.md'):
        post    = frontmatter.load(str(note_path))
        from_id = post.get('id', note_path.stem)
        for lnk in post.get('links', []):
            if not isinstance(lnk, dict): continue
            to_id = lnk.get('id', '')
            key   = tuple(sorted([from_id, to_id]))
            if key in seen or not to_id: continue
            seen.add(key)
            edges.append({'from': from_id, 'to': to_id,
                          'similarity': round(float(lnk.get('similarity', 0)), 4),
                          'type': 'semantic'})
    return edges

def export_graph(nodes, edges, output=GRAPH_PATH):
    graph = {'nodes': nodes, 'edges': edges, 'metadata': {
        'generated_at': datetime.now(timezone.utc).isoformat(),
        'total_nodes': len(nodes), 'total_edges': len(edges)}}
    output.write_text(json.dumps(graph, indent=2), encoding='utf-8')
    print(f'[OK] {len(nodes)} nodes, {len(edges)} edges -> {output}')

if __name__ == '__main__':
    export_graph(build_nodes(), build_edges())
```

---

### Step 3.2 — Create `templates/graph.html`

The graph HTML file uses **vis-network 9.x** loaded from CDN.
It is loaded at runtime by `app.py`, which replaces the placeholder:
`/*GRAPH_JSON*/null` with the serialized graph data.

**Node color mapping by PARA category:**

| Category | Background | Border |
|----------|-----------|--------|
| Projects | #6366f1 (indigo) | #818cf8 |
| Areas | #22c55e (green) | #4ade80 |
| Resources | #eab308 (yellow) | #facc15 |
| Archives | #ef4444 (red) | #f87171 |

**Physics config:**
- Solver: Barnes-Hut
- Gravitational constant: -4000 (clusters well)
- Spring length: 120px
- Interaction: hover enabled, tooltipDelay: 0ms

**Hover tooltip structure:**
```
{category}
{label (summary)}
{content_preview}
{#tag1 #tag2 #tag3}
```

**Injection pattern in `app.py`:**
```python
html = template.replace('/*GRAPH_JSON*/null', json.dumps(graph_data))
st.components.v1.html(html, height=620, scrolling=False)
```

---

### Step 3.3 — Initial `app.py` (Week 3, graph tab only)

```python
# app.py — Week 3 skeleton (graph tab only)
import json
from pathlib import Path
import streamlit as st
from config import GRAPH_PATH, WIKI_DIR, PARA_CATEGORIES
from build_graph import build_nodes, build_edges, export_graph

st.set_page_config(page_title='SecondSelf', page_icon='🧠', layout='wide')

with st.sidebar:
    st.title('🧠 SecondSelf')
    notes = list(WIKI_DIR.rglob('*.md'))
    st.metric('Total Notes', len(notes))
    if st.button('🔄 Rebuild Graph'):
        with st.spinner('Rebuilding ...'):
            export_graph(build_nodes(), build_edges())
        st.success('Done!')

st.header('🧠 Brain Graph')
if not GRAPH_PATH.exists():
    st.warning("No graph.json found. Click 'Rebuild Graph' in the sidebar.")
else:
    graph_data = json.loads(GRAPH_PATH.read_text(encoding='utf-8'))
    template   = (Path('templates') / 'graph.html').read_text(encoding='utf-8')
    graph_html = template.replace('/*GRAPH_JSON*/null', json.dumps(graph_data))
    st.components.v1.html(graph_html, height=620, scrolling=False)
    meta = graph_data['metadata']
    st.caption(f"{meta['total_nodes']} notes / {meta['total_edges']} links")
```

### Step 3.4 — Run Week 3

```bash
python build_graph.py
streamlit run app.py
# Open localhost:8501
```

### Week 3 Acceptance Gate

| Check | Expected |
|-------|----------|
| `python build_graph.py` | Valid `graph.json` with nodes + edges + metadata |
| Graph renders | Force-directed graph visible at `localhost:8501` |
| Hover tooltip | Summary + tags show on node hover |
| Node colors | 4 distinct colors (one per PARA category) |
| Drag + zoom | Both interactions work |
| Legend visible | Color key in bottom-left corner |

---

## Week 4 — The Oracle: Ask It Anything, Ship It Public

**Goal:** Add RAG-powered Q&A, complete the Streamlit UI, and deploy to a public URL.

---

### Step 4.1 — Implement `ask.py`

#### RAG Pipeline

```
User question
     |
     v
  Embed question with BGE query instruction prefix:
  'Represent this sentence for searching relevant passages: {question}'
  (BAAI/bge-base-en-v1.5 -- asymmetric retrieval mode)
     |
     v
  Cosine search against embeddings/index.pkl
  (notes were encoded as plain text -- BGE symmetric mode)
  -> Top-K most relevant notes (default K=5)
     |
     v
  Build context: concatenate summaries + 400-char excerpts
  (budget capped at RAG_MAX_TOKENS * 4 chars = 12000 chars)
     |
     v
  LLM call (Groq/Llama3, JSON mode)
  -> {answer, sources, confidence}
```

#### Key Functions

```python
def ask(question: str, top_k: int = RAG_TOP_K) -> dict:
    # Returns {'answer': str, 'sources': list[str], 'confidence': str}

def _embed_question(question: str) -> np.ndarray:
    # Prepends BGE query instruction for asymmetric (query->passage) retrieval
    # This is DIFFERENT from how notes are encoded (plain text, symmetric mode)
    instr = 'Represent this sentence for searching relevant passages: '
    return _get_model().encode([instr + question])[0]

def _retrieve_notes(q_embedding, index, top_k) -> list[dict]:
    # Sorted by cosine similarity, returns top_k dicts with id/summary/content

def _build_context(notes, max_tokens) -> str:
    # Concatenates [NOTE id=X] blocks until token budget exhausted

def _call_llm(context, question) -> dict:
    # Groq JSON-mode call with RAG system prompt
```

#### RAG System Prompt

```
You are SecondSelf, an AI that answers questions using ONLY
the user's own knowledge base notes below. Return JSON:
{
  "answer": "...",
  "sources": ["note_id_1", "note_id_2"],
  "confidence": "high|medium|low"
}
If the notes lack sufficient information, state that clearly.
```

---

### Step 4.2 — Complete `app.py` (Graph + Ask + Sidebar Capture)

#### App Structure

```
+------------------------------------------------------+
|  Sidebar                | Main Content               |
|                         |                            |
|  🧠 SecondSelf          | [📊 Brain Graph] [🔍 Ask] |
|  ─────────────────      |                            |
|  Stats: X notes         | Tab 1: vis-network graph   |
|         Y captures      |   - 620px tall             |
|  ─────────────────      |   - hover tooltips         |
|  Quick Capture          |   - color by PARA          |
|  [text area]            |   - drag + zoom            |
|  [💾 Capture]           |                            |
|  ─────────────────      | Tab 2: RAG search          |
|  [🔄 Rebuild Graph]     |   - question input         |
|  ─────────────────      |   - [🔍 Ask] button        |
|  Recent Captures        |   - answer + confidence    |
|  . note · 2026-07-30    |   - source note IDs        |
+------------------------------------------------------+
```

#### Sidebar Features
- **Stats:** total wiki notes, raw captures, per-PARA-category counts
- **Quick Capture:** text area -> `capture(content, source='ui')` -> success toast
- **Rebuild Graph:** regenerates `graph.json` on demand
- **Recent Captures:** last 5 captures with type + date

#### Ask Tab Features
- Text input for natural language question
- `🔍 Ask` primary button triggers RAG pipeline
- Answer displayed as markdown (supports lists, headers, bold)
- Confidence badge: 🟢 high / 🟡 medium / 🔴 low
- Source note IDs shown in code block
- Error handling: `FileNotFoundError` caught and shown as `st.error`

---

### Step 4.3 — `tests/test_ask.py`

```python
# tests/test_ask.py
import numpy as np
import pytest
from unittest.mock import patch, MagicMock
from ask import _cosine, _build_context, _retrieve_notes

def test_cosine_identical():
    v = np.array([1.0, 0.0])
    assert _cosine(v, v) == pytest.approx(1.0)

def test_cosine_orthogonal():
    assert _cosine(np.array([1.0,0.0]), np.array([0.0,1.0])) == pytest.approx(0.0)

def test_build_context_respects_budget():
    notes = [{'id': f'n{i}', 'summary': 'S', 'content': 'x'*500,
              'category': 'R', 'tags': []} for i in range(20)]
    ctx = _build_context(notes, max_tokens=100)
    assert len(ctx) < 2000

def test_retrieve_notes_returns_top_k():
    q = np.array([1.0, 0.0])
    index = {f'n{i}': {'vector': np.array([1.0 - i*0.1, 0.0]), 'title': f'Note {i}'}
             for i in range(10)}
    with patch('ask._find_note_path') as mp, patch('ask.frontmatter.load') as ml:
        mp.return_value = MagicMock()
        fmp = MagicMock(); fmp.get.return_value = ''; fmp.content = ''
        ml.return_value = fmp
        results = _retrieve_notes(q, index, top_k=3)
    assert len(results) <= 3
```

### Step 4.4 — Deploy to Streamlit Cloud

#### Pre-deploy Checklist

```bash
# Generate final graph.json
python build_graph.py

# Verify locally
streamlit run app.py

# Commit (never commit .env, raw/, wiki/, embeddings/)
git add requirements.txt config.py capture.py classify.py
git add link.py build_graph.py ask.py app.py
git add graph.json templates/ docs/ tests/
git add README.md .gitignore .env.example
git commit -m "feat: complete SecondSelf pipeline - all 4 weeks"
git push origin main
```

#### Streamlit Cloud Steps

| Step | Action |
|------|--------|
| 1 | Go to [share.streamlit.io](https://share.streamlit.io) -> New app |
| 2 | Connect your GitHub repository |
| 3 | Set **Main file path:** `app.py` |
| 4 | Add secret: `GROQ_API_KEY = "your_key_here"` |
| 5 | Click **Deploy** (wait ~2 minutes) |
| 6 | Copy public URL and verify |

#### Alternative: HuggingFace Spaces

```
HF Spaces -> New Space -> Streamlit SDK -> Upload repo
Settings -> Secrets -> Add GROQ_API_KEY
```

### Week 4 Acceptance Gate

| Check | Expected |
|-------|----------|
| `python ask.py "question"` | Returns answer + sources + confidence |
| Both tabs present | Graph tab and Ask tab both work |
| Confidence badge | 🟢🟡🔴 displayed after answer |
| Quick Capture | Sidebar input saves to `raw/` |
| App deployed | Public HTTPS URL responds in < 5 seconds |
| End-to-end verified | Capture -> classify -> link -> ask works on live URL |

---

## Full Pipeline Smoke Test

Run after all 4 weeks to verify end-to-end:

```bash
# 1. Capture a new note
python capture.py "Machine learning involves training models on data to make predictions"

# 2. Classify it
python classify.py

# 3. Embed and link
python link.py

# 4. Rebuild graph
python build_graph.py

# 5. Ask a question
python ask.py "What do I know about machine learning?"

# 6. Run all tests
pytest tests/ -v

# 7. Launch app
streamlit run app.py
```

---

## `README.md` Scaffold

```markdown
# SecondSelf — Your AI-Powered Second Brain

> Capture anything. Auto-classify. Auto-link. Visualize. Ask anything.

## Setup

    git clone https://github.com/{you}/secondself && cd secondself
    python -m venv venv && source venv/bin/activate
    pip install -r requirements.txt
    cp .env.example .env  # Add your GROQ_API_KEY

## Usage

    python capture.py "Your note, URL, or file path"
    python classify.py && python link.py
    python build_graph.py && streamlit run app.py

## Live Demo
[your-url.streamlit.app](https://your-url.streamlit.app)

## Tech Stack
Python 3.11 · Groq/Llama3 · sentence-transformers · vis-network · Streamlit
```

---

## Implementation Risk Register

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|-----------|
| Groq rate limit during batch classify | Medium | Medium | `time.sleep(2)` + 3x retry built in |
| LLM returns invalid JSON | Medium | Low | `_parse_llm_response` regex fallback; defaults to Archives |
| Embedding model slow on CPU | Low | Medium | Batch size 32; model cached after first load |
| Streamlit iframe too small | Low | Low | Fixed 620px; user can resize browser |
| Cosine threshold too strict (no links) | Medium | Medium | Lower `LINK_THRESHOLD` in `config.py` (try 0.60) |
| `graph.json` too large for HTML injection | Low | Medium | Pre-filter to top 200 nodes by degree |
| Missing API key at deploy | Low | High | Add to Streamlit Cloud secrets before deploying |
| Wiki notes accidentally pushed to GitHub | Medium | High | `.gitignore` must exclude `wiki/` — verify before push |

---

## Canonical File Creation Order

```
Phase 0   config.py, requirements.txt, .env.example, .gitignore
Week 1    capture.py, tests/test_capture.py
Week 2a   classify.py, tests/test_classify.py
Week 2b   link.py, tests/test_link.py
Week 3a   build_graph.py
Week 3b   templates/graph.html
Week 3c   app.py (graph tab only)
Week 4a   ask.py, tests/test_ask.py
Week 4b   app.py (full: graph + ask + sidebar)
Week 4c   README.md
Deploy    graph.json committed, Streamlit Cloud setup, public URL
```

---

*Generated: 2026-07-30 | SecondSelf Implementation Plan v1.0*