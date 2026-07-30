---
classified_at: '2026-07-19T04:49:46+00:00'
file_extension: .md
linked_at: '2026-07-23T08:55:27+00:00'
model: llama-3.1-8b-instant
original_filename: architecture_plan.md
original_title: Architecture Plan
para_category: Resources
raw_file: 20260719_095826_05266688_Architecture_Plan.md
related_notes:
- para_category: Projects
  score: 0.854
  slug: second-brain-implementation-plan
  title: Second Brain Implementation Plan
- para_category: Projects
  score: 0.7729
  slug: implement-semantic-auto-linking-in-phase-2
  title: Implement Semantic Auto-Linking in Phase 2
- para_category: Resources
  score: 0.7551
  slug: second-brain-data-flow-and-streamlit-ui
  title: Second Brain Data Flow and Streamlit UI
- para_category: Resources
  score: 0.6466
  slug: zettelkasten-method
  title: Zettelkasten Method
- para_category: Resources
  score: 0.6417
  slug: knowledge-graph-overview
  title: Knowledge Graph Overview
- para_category: Resources
  score: 0.6235
  slug: ais-impact-on-knowledge-work
  title: AI's Impact on Knowledge Work
- para_category: Resources
  score: 0.6146
  slug: retrieval-augmented-generation-rag
  title: Retrieval-Augmented Generation (RAG)
- para_category: Projects
  score: 0.5504
  slug: project-timeline-discussion
  title: Project Timeline Discussion
- para_category: Resources
  score: 0.5204
  slug: aristotle-on-knowledge-and-ignorance
  title: Aristotle on Knowledge and Ignorance
- para_category: Resources
  score: 0.5039
  slug: zettelkasten-note-taking-method
  title: Zettelkasten Note-Taking Method
source: D:\projects\SECOND BRAIN\docs\architecture_plan.md
source_type: file
summary: A personal knowledge management system using a sequential pipeline for data
  ingestion and user interaction.
tags:
- second-brain
- system-architecture
- knowledge-management
timestamp: '2026-07-19T04:28:26+00:00'
title: Second Brain System Architecture Plan
uuid: 50c5050a-ae29-4ea6-b6a7-30582e923f66
---

> **Source file:** `architecture_plan.md`

# Second Brain: System Architecture Plan

## 1. System Overview
The Second Brain is a personal knowledge management system designed to automatically ingest, organize, and synthesize scattered information. It transitions from a passive storage system to an active, self-organizing "brain" capable of answering natural language questions based on the user's accumulated knowledge.

## 2. High-Level Architecture
The system follows a sequential pipeline from data ingestion to user interaction, visualized below:

```mermaid
graph TD
    A[User Input: Note/Link/File] -->|Capture CLI| B(raw/ Directory)
    B -->|classify.py + LLM| C{Processing Engine}
    C -->|PARA Tags & Summary| D(wiki/ Directory)
    D -->|link.py + Embeddings| E[Vector / Similarity Engine]
    E -->|Auto-links| D
    D -->|build_graph.py| F(graph.json)
    F --> G[Streamlit UI]
    D -->|ask.py + LLM| H[RAG Query Engine]
    H --> G
```

## 3. Core Components

### 3.1. Ingestion Layer (`capture.py`)
- **Purpose**: Provides a unified entry point for all data types.
- **Functionality**: Takes arbitrary input (text, URLs, files), assigns a unique identifier (UUID) and a timestamp, and saves the raw content to the local file system.
- **Storage Strategy**: Append-only local storage in the `raw/` directory.

### 3.2. Knowledge Processing Engine
This engine is responsible for elevating raw data into structured knowledge.
- **Auto-Classification (`classify.py`)**: 
  - Reads from `raw/`.
  - Integrates with a lightweight/free LLM API (Groq / Llama 3).
  - Prompts the LLM to categorize the content using the PARA method (Projects, Areas, Resources, Archives), generate tags, and create a one-line summary.
  - Moves processed files to the `wiki/` directory with structured frontmatter (YAML).
- **Auto-Linking (`link.py`)**:
  - Utilizes local `sentence-transformers` to compute vector embeddings of the note content.
  - Computes cosine similarity between the new note and all existing notes in `wiki/`.
  - Automatically injects bidirectional links (markdown links) into files that exceed a predefined similarity threshold.

### 3.3. Data & Graph Layer
- **File System**: Serves as the primary database. Markdown files in `wiki/` act as the source of truth.
- **Graph Builder (`build_graph.py`)**:
  - Parses the `wiki/` directory, reading frontmatter and markdown links.
  - Constructs an in-memory graph representation (Nodes = Notes, Edges = Links).
  - Serializes the graph to `graph.json` for frontend consumption.

### 3.4. Presentation & Query Layer (Streamlit App)
- **Retrieval-Augmented Generation (`ask.py`)**:
  - Takes natural language queries.
  - Embeds the query and performs a similarity search against the knowledge base embeddings.
  - Retrieves top-K relevant notes and passes them as context to the LLM (Groq / Llama 3) to synthesize a direct answer.
- **User Interface (`app.py`)**:
  - Built with Streamlit for rapid deployment.
  - **Graph View**: Renders `graph.json` using a JavaScript graph library integration (e.g., `streamlit-agraph` or `vis-network`), enabling hover, drag, and zoom functionality.
  - **Search Interface**: Provides a chat-like interface to interact with `ask.py`.

## 4. Technology Stack
- **Language**: Python 3
- **Local Embeddings**: `sentence-transformers` (Hugging Face)
- **LLM Synthesis & Classification**: Groq API (Llama 3)
- **Frontend / UI**: Streamlit
- **Graph Visualization**: `vis-network` / `Cytoscape.js` (via Streamlit component)
- **Deployment**: Streamlit Cloud or Hugging Face Spaces

## 5. Data Flow & State Management
1. **Raw State**: Unstructured data lands in `raw/` with a UUID.
2. **Structured State**: Data is enriched with PARA metadata and stored in `wiki/`.
3. **Relational State**: Embeddings are calculated; similarities are explicitly written as markdown links in `wiki/`.
4. **Presentation State**: `graph.json` acts as a materialized view of the relational state for the UI.


<!-- RELATED_NOTES_START -->
## Related Notes
- [Second Brain Implementation Plan](../Projects/second-brain-implementation-plan.md) (Match: 85%)
- [Implement Semantic Auto-Linking in Phase 2](../Projects/implement-semantic-auto-linking-in-phase-2.md) (Match: 77%)
- [Second Brain Data Flow and Streamlit UI](second-brain-data-flow-and-streamlit-ui.md) (Match: 75%)
- [Zettelkasten Method](zettelkasten-method.md) (Match: 64%)
- [Knowledge Graph Overview](knowledge-graph-overview.md) (Match: 64%)
- [AI's Impact on Knowledge Work](ais-impact-on-knowledge-work.md) (Match: 62%)
- [Retrieval-Augmented Generation (RAG)](retrieval-augmented-generation-rag.md) (Match: 61%)
- [Project Timeline Discussion](../Projects/project-timeline-discussion.md) (Match: 55%)
- [Aristotle on Knowledge and Ignorance](aristotle-on-knowledge-and-ignorance.md) (Match: 52%)
- [Zettelkasten Note-Taking Method](zettelkasten-note-taking-method.md) (Match: 50%)
<!-- RELATED_NOTES_END -->