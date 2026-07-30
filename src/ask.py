"""
ask.py — Second Brain RAG Query Engine (Phase 4.1)

Accepts a natural language query, performs a semantic search to find the most
relevant notes in the wiki/, and then passes the context to the Groq LLM to
synthesize an answer.

Usage:
    python src/ask.py "What did I write about project management?"
"""

import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import click
import frontmatter
from dotenv import load_dotenv
from groq import Groq, APIConnectionError, APIStatusError, RateLimitError
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich import box

console = Console()

# ---------------------------------------------------------------------------
# Setup and Defaults
# ---------------------------------------------------------------------------
load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_WIKI_DIR = ROOT_DIR / "wiki"
DEFAULT_ENGINE = os.getenv("LINK_ENGINE", "transformers")

# ---------------------------------------------------------------------------
# Semantic Search Components (from search.py)
# ---------------------------------------------------------------------------
def _build_note_representation(post: frontmatter.Post) -> str:
    title = str(post.get("title") or "")
    summary = str(post.get("summary") or "")
    tags = post.get("tags")
    tags_str = ""
    if isinstance(tags, list):
        tags_str = ", ".join(str(t) for t in tags)
    elif isinstance(tags, str):
        tags_str = tags
    body = post.content or ""
    body_preview = body[:500]
    return f"{title}\n{tags_str}\n{summary}\n{body_preview}"

def _search_tfidf(query: str, texts: List[str]) -> Any:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    vectorizer = TfidfVectorizer()
    all_texts = texts + [query]
    tfidf_matrix = vectorizer.fit_transform(all_texts)
    similarities = cosine_similarity(tfidf_matrix[:-1], tfidf_matrix[-1:])
    return similarities.flatten()

def _search_transformers(query: str, texts: List[str]) -> Any:
    from sentence_transformers import SentenceTransformer
    import numpy as np
    model = SentenceTransformer("BAAI/bge-small-en-v1.5")
    query_prompt = "Represent this sentence for searching relevant passages: " + query
    doc_embeddings = model.encode(texts, show_progress_bar=False)
    query_embedding = model.encode([query_prompt], show_progress_bar=False)
    
    doc_norms = np.linalg.norm(doc_embeddings, axis=1, keepdims=True)
    doc_norms = np.where(doc_norms == 0, 1e-9, doc_norms)
    query_norm = np.linalg.norm(query_embedding, axis=1, keepdims=True)
    query_norm = np.where(query_norm == 0, 1e-9, query_norm)
    
    similarities = np.dot(doc_embeddings, query_embedding.T) / (doc_norms @ query_norm.T)
    return similarities.flatten()

# ---------------------------------------------------------------------------
# LLM Synthesis Component
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are a helpful personal knowledge assistant (the "Second Brain Oracle").
You will be provided with a user's question and a set of context notes retrieved from their personal wiki.
Your task is to synthesize a comprehensive, well-structured answer based ONLY on the provided context notes.

Rules:
- If the answer cannot be found in the provided notes, clearly state that you do not know based on the current context. Do not hallucinate or use outside knowledge.
- Whenever you make a claim or draw information from a note, cite your source using the note's Title or Filename (e.g., "[Title]" or "[Filename]").
- Use markdown formatting (bullet points, bold text, etc.) to make your answer easy to read.
"""

def generate_answer(client: Groq, model: str, query: str, context_notes: List[Dict[str, Any]]) -> str:
    # Build context string
    context_str = ""
    for idx, note in enumerate(context_notes):
        title = note["post"].get("title", note["file"].stem)
        body = note["post"].content or ""
        context_str += f"--- Note {idx + 1}: {title} (File: {note['file'].name}) ---\n"
        context_str += f"{body}\n\n"
        
    user_prompt = f"User Query: {query}\n\nContext Notes:\n{context_str}"
    
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
            max_tokens=1024,
        )
        return response.choices[0].message.content or ""
    except (APIConnectionError, APIStatusError, RateLimitError) as exc:
        raise RuntimeError(f"Groq API error: {exc}") from exc

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def answer_query(query: str, wiki_dir: Path, top_k: int = 5, engine: str | None = None, model: str | None = None) -> tuple[str, list[dict]]:
    """
    Core function to retrieve context and synthesize an answer.
    Useful for importing into other modules (like Streamlit UI).
    """
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key or api_key == "your_groq_api_key_here":
        raise ValueError("GROQ_API_KEY is not set. Please set it in your .env file.")
        
    effective_model: str = model or os.getenv("GROQ_MODEL") or "llama-3.1-8b-instant"
    client = Groq(api_key=api_key)
    
    # 1. Gather all markdown files
    note_files = sorted(f for f in wiki_dir.glob("**/*.md") if f.name != ".gitkeep")
    if not note_files:
        raise ValueError("No processed notes found in wiki/ directory.")
        
    # 2. Load all notes and build representations
    posts: List[frontmatter.Post] = []
    representations: List[str] = []
    for file_path in note_files:
        post = frontmatter.load(str(file_path))
        posts.append(post)
        representations.append(_build_note_representation(post))
        
    # 3. Retrieve Top-K Context Notes
    active_engine = engine if engine is not None else DEFAULT_ENGINE
    
    scores = []
    if active_engine == "transformers":
        try:
            scores = _search_transformers(query, representations)
        except Exception as exc:
            # Fall back to TF-IDF
            active_engine = "tfidf"
            
    if active_engine == "tfidf":
        scores = _search_tfidf(query, representations)
            
    results = []
    for idx, score in enumerate(scores):
        results.append({
            "file": note_files[idx],
            "post": posts[idx],
            "score": float(score)
        })
        
    results.sort(key=lambda x: x["score"], reverse=True)
    top_results = results[:top_k]
    
    # 4. Synthesize Answer with LLM
    answer = generate_answer(client, effective_model, query, top_results)
    
    return answer, top_results

@click.command()
@click.argument("query", type=str)
@click.option("--top-k", "-k", default=5, type=int, help="Number of notes to retrieve for context.")
@click.option("--engine", "-e", type=click.Choice(["transformers", "tfidf"]), default=None, help=f"Embedding engine to use (default: {DEFAULT_ENGINE})")
@click.option("--wiki-dir", type=click.Path(exists=True, file_okay=False, dir_okay=True, path_type=Path), default=DEFAULT_WIKI_DIR, help="Path to the wiki directory.")
@click.option("--model", default=None, help="Groq model to use (default: from GROQ_MODEL env var or llama-3.1-8b-instant).")
def main(query: str, top_k: int, engine: str | None, wiki_dir: Path, model: str | None) -> None:
    """
    RAG Query Engine: Ask a question and get an answer synthesized from your notes.
    """
    console.rule("[bold cyan]Second Brain -- RAG Query Engine (The Oracle)[/bold cyan]")
    
    with console.status("[bold green]Searching your notes...[/bold green]"):
        try:
            answer, top_results = answer_query(query, wiki_dir, top_k, engine, model)
        except ValueError as e:
            console.print(f"[red]{e}[/red]")
            sys.exit(1)
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")
            sys.exit(1)
            
    console.print(f"  [green]Retrieved {len(top_results)} relevant notes for context.[/green]")
    for res in top_results:
        title = res["post"].get("title", res["file"].stem)
        console.print(f"  [dim]- {title} ({int(res['score'] * 100)}% match)[/dim]")
    
    # 5. Display Answer
    console.print()
    console.rule(f"[bold yellow]Answer to: \"{query}\"[/bold yellow]")
    console.print(Markdown(answer))
    console.print()

if __name__ == "__main__":
    main()
