"""
search.py — Second Brain Semantic Search CLI

Performs semantic (or TF-IDF) search on the processed notes in wiki/
using the sentence-transformers model (BAAI/bge-small-en-v1.5).
"""

import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import click
import frontmatter
from dotenv import load_dotenv
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table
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
# Representations
# ---------------------------------------------------------------------------
def _build_note_representation(post: frontmatter.Post) -> str:
    """Build a unified text representation of a note for similarity computation."""
    title = str(post.get("title") or "")
    summary = str(post.get("summary") or "")
    
    tags = post.get("tags")
    tags_str = ""
    if isinstance(tags, list):
        tags_str = ", ".join(str(t) for t in tags)
    elif isinstance(tags, str):
        tags_str = tags
        
    body = post.content or ""
    # Use first 500 characters of the body to keep representation dense and focused
    body_preview = body[:500]
    
    return f"{title}\n{tags_str}\n{summary}\n{body_preview}"

# ---------------------------------------------------------------------------
# Similarity Engines
# ---------------------------------------------------------------------------
def _search_tfidf(query: str, texts: List[str]) -> Any:
    """Compute similarities using TF-IDF."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    
    vectorizer = TfidfVectorizer()
    all_texts = texts + [query]
    tfidf_matrix = vectorizer.fit_transform(all_texts)
    
    # Calculate cosine similarity between all docs (0 to N-1) and the query (N)
    similarities = cosine_similarity(tfidf_matrix[:-1], tfidf_matrix[-1:])
    return similarities.flatten()

def _search_transformers(query: str, texts: List[str]) -> Any:
    """Compute similarities using Sentence Transformers."""
    from sentence_transformers import SentenceTransformer
    import numpy as np
    
    model = SentenceTransformer("BAAI/bge-small-en-v1.5")
    
    # Encode documents and query (BGE requires a prompt for queries)
    query_prompt = "Represent this sentence for searching relevant passages: " + query
    
    doc_embeddings = model.encode(texts, show_progress_bar=False)
    query_embedding = model.encode([query_prompt], show_progress_bar=False)
    
    # Calculate cosine similarity
    doc_norms = np.linalg.norm(doc_embeddings, axis=1, keepdims=True)
    doc_norms = np.where(doc_norms == 0, 1e-9, doc_norms)
    
    query_norm = np.linalg.norm(query_embedding, axis=1, keepdims=True)
    query_norm = np.where(query_norm == 0, 1e-9, query_norm)
    
    similarities = np.dot(doc_embeddings, query_embedding.T) / (doc_norms @ query_norm.T)
    return similarities.flatten()

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
@click.command()
@click.argument("query", type=str)
@click.option(
    "--top-k", "-k",
    default=3,
    type=int,
    help="Number of results to return.",
)
@click.option(
    "--engine", "-e",
    type=click.Choice(["transformers", "tfidf"]),
    default=None,
    help=f"Embedding engine to use (default: {DEFAULT_ENGINE})",
)
@click.option(
    "--wiki-dir",
    type=click.Path(exists=True, file_okay=False, dir_okay=True, path_type=Path),
    default=DEFAULT_WIKI_DIR,
    help="Path to the wiki directory.",
)
def main(query: str, top_k: int, engine: str | None, wiki_dir: Path) -> None:
    """
    Search your Second Brain notes semantically.
    """
    console.rule("[bold cyan]Second Brain -- Semantic Search[/bold cyan]")
    
    # 1. Gather all markdown files (skipping .gitkeep)
    note_files = sorted(
        f for f in wiki_dir.glob("**/*.md") if f.name != ".gitkeep"
    )
    
    if not note_files:
        console.print("[yellow]No processed notes found in wiki/ directory.[/yellow]")
        sys.exit(0)
        
    # 2. Load all notes and build representations
    posts: List[frontmatter.Post] = []
    representations: List[str] = []
    
    for file_path in note_files:
        post = frontmatter.load(str(file_path))
        posts.append(post)
        representations.append(_build_note_representation(post))
        
    # 3. Compute similarities
    active_engine = engine if engine is not None else DEFAULT_ENGINE
    scores = []
    
    if active_engine == "transformers":
        try:
            scores = _search_transformers(query, representations)
        except Exception as exc:
            console.print(f"  [yellow]Transformers failed to load ({exc}). Falling back to TF-IDF...[/yellow]")
            active_engine = "tfidf"
            
    if active_engine == "tfidf":
        try:
            scores = _search_tfidf(query, representations)
        except Exception as exc:
            console.print(f"[red]Error performing TF-IDF search: {exc}[/red]")
            sys.exit(1)
            
    # 4. Sort and display results
    results = []
    for idx, score in enumerate(scores):
        results.append({
            "file": note_files[idx],
            "post": posts[idx],
            "score": float(score)
        })
        
    results.sort(key=lambda x: x["score"], reverse=True)
    
    console.print(f"  Query  : [bold yellow]\"{query}\"[/bold yellow]")
    console.print(f"  Engine : [cyan]{active_engine}[/cyan]")
    console.print(f"  Results: (Showing top {min(top_k, len(results))} matches)\n")
    
    PARA_COLORS = {
        "Projects":  "bright_blue",
        "Areas":     "bright_green",
        "Resources": "bright_yellow",
        "Archives":  "dim white",
    }
    
    for idx, res in enumerate(results[:top_k]):
        post = res["post"]
        score = res["score"]
        file_path = res["file"]
        
        # pyrefly: ignore [missing-attribute]
        cat = str(post.get("para_category") or "Unclassified")
        color = PARA_COLORS.get(cat, "white")
        # pyrefly: ignore [missing-attribute]
        tags_str = ", ".join(f"#{t}" for t in (post.get("tags") or []))
        
        # pyrefly: ignore [missing-attribute]
        title = str(post.get("title") or file_path.stem)
        # pyrefly: ignore [missing-attribute]
        summary = str(post.get("summary") or "")
        
        # pyrefly: ignore [missing-attribute]
        console.print(f"  [bold green]{idx + 1}. {title}[/bold green] [dim]({file_path.name})[/dim]")
        # pyrefly: ignore [unsupported-operation]
        console.print(f"     [{color}]{cat:<10}[/{color}]  Match: [bold green]{int(score * 100)}%[/bold green]")
        if tags_str:
            console.print(f"     [dim magenta]{tags_str}[/dim magenta]")
        if summary:
            console.print(f"     [dim]Summary: {summary}[/dim]")
        console.print()

if __name__ == "__main__":
    main()
