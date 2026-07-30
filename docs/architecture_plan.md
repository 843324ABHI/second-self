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
