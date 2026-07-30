"""
link.py — Second Brain Auto-Linking CLI (Phase 2.2)

Reads all processed notes from wiki/, generates embeddings (Transformers or TF-IDF),
computes cosine similarity, and injects bidirectional links both in frontmatter
and as a markdown list at the bottom of the files.
"""

import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import click
import frontmatter
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table
from rich import box

# Setup console
console = Console()

# ---------------------------------------------------------------------------
# Setup and Defaults
# ---------------------------------------------------------------------------
load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_WIKI_DIR = ROOT_DIR / "wiki"

# Default similarity threshold: 0.35 (recommended & approved for all-MiniLM)
DEFAULT_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.35"))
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
def _compute_similarity_matrix_tfidf(texts: List[str]) -> Any:
    """Compute cosine similarity matrix using TF-IDF."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(texts)
    return cosine_similarity(tfidf_matrix, tfidf_matrix)

def _compute_similarity_matrix_transformers(texts: List[str]) -> Any:
    """Compute cosine similarity matrix using Sentence Transformers."""
    from sentence_transformers import SentenceTransformer
    import numpy as np
    
    # Lightweight, fast, high-quality SentenceTransformer model
    model = SentenceTransformer("BAAI/bge-small-en-v1.5")
    embeddings = model.encode(texts, show_progress_bar=False)
    
    # Calculate pairwise cosine similarity
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1e-9, norms)
    similarity_matrix = np.dot(embeddings, embeddings.T) / (norms @ norms.T)
    return similarity_matrix

def compute_similarity(texts: List[str], engine: str) -> Tuple[Any, str]:
    """
    Compute similarity matrix using the requested engine.
    If the requested engine fails (e.g. missing dependencies), falls back to TF-IDF.
    """
    if engine == "transformers":
        try:
            console.print("  Engine  : [cyan]Sentence Transformers (BAAI/bge-small-en-v1.5)[/cyan]")
            matrix = _compute_similarity_matrix_transformers(texts)
            return matrix, "transformers"
        except Exception as exc:
            console.print(f"  [yellow]Transformers failed to load ({exc}). Falling back to TF-IDF...[/yellow]")
            engine = "tfidf"
            
    if engine == "tfidf":
        try:
            console.print("  Engine  : [cyan]Scikit-Learn TF-IDF[/cyan]")
            matrix = _compute_similarity_matrix_tfidf(texts)
            return matrix, "tfidf"
        except Exception as exc:
            console.print(f"  [red]TF-IDF failed to load ({exc}).[/red]")
            raise RuntimeError("No similarity engine could be loaded.") from exc
            
    raise ValueError(f"Unknown engine: {engine}")

# ---------------------------------------------------------------------------
# File Operations
# ---------------------------------------------------------------------------
def _update_file_links(
    file_path: Path,
    related_notes: List[Dict[str, Any]],
    dry_run: bool
) -> None:
    """
    Idempotently update a note file's frontmatter and markdown body with related notes.
    """
    post = frontmatter.load(str(file_path))
    
    # 1. Update frontmatter metadata
    post.metadata.pop("related_notes", None)
    post.metadata.pop("linked_at", None)
    
    if related_notes:
        post.metadata["related_notes"] = related_notes
        post.metadata["linked_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        
    # 2. Update markdown body (strip existing RELATED_NOTES block)
    content = post.content or ""
    cleaned_content = re.sub(
        r"\s*<!-- RELATED_NOTES_START -->.*?<!-- RELATED_NOTES_END -->",
        "",
        content,
        flags=re.DOTALL
    ).strip()
    
    new_content = cleaned_content
    if related_notes:
        links_md = ["\n\n<!-- RELATED_NOTES_START -->", "## Related Notes"]
        for note in related_notes:
            score_pct = int(note["score"] * 100)
            
            # Reconstruct destination path relative to file_path's parent directory
            dest_cat = note.get("para_category", "")
            if dest_cat:
                dest_path = file_path.parent.parent / dest_cat / f"{note['slug']}.md"
            else:
                dest_path = file_path.parent / f"{note['slug']}.md"
                
            rel_path = os.path.relpath(dest_path, file_path.parent)
            rel_path = rel_path.replace("\\", "/")
            
            links_md.append(f"- [{note['title']}]({rel_path}) (Match: {score_pct}%)")
        links_md.append("<!-- RELATED_NOTES_END -->")
        new_content += "\n" + "\n".join(links_md)
        
    post.content = new_content
    
    if not dry_run:
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(frontmatter.dumps(post))

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
@click.command()
@click.option(
    "--threshold", "-t",
    default=None,
    type=float,
    help=f"Cosine similarity threshold (default: {DEFAULT_THRESHOLD})",
)
@click.option(
    "--engine", "-e",
    type=click.Choice(["transformers", "tfidf"]),
    default=None,
    help=f"Embedding engine to use (default: {DEFAULT_ENGINE})",
)
@click.option(
    "--dry-run",
    is_flag=True,
    default=False,
    help="Print matches without updating markdown files.",
)
@click.option(
    "--wiki-dir",
    type=click.Path(exists=True, file_okay=False, dir_okay=True, path_type=Path),
    default=DEFAULT_WIKI_DIR,
    help="Path to the wiki directory.",
)
def main(threshold: float | None, engine: str | None, dry_run: bool, wiki_dir: Path) -> None:
    """
    Scan wiki notes, calculate pairwise cosine similarity, and build bidirectional links.
    """
    console.rule("[bold cyan]Second Brain -- Semantic Auto-Linking (Phase 2.2)[/bold cyan]")
    
    effective_threshold = threshold if threshold is not None else DEFAULT_THRESHOLD
    effective_engine = engine if engine is not None else DEFAULT_ENGINE
    
    console.print(f"  Wiki Dir  : [cyan]{wiki_dir.resolve()}[/cyan]")
    console.print(f"  Threshold : [cyan]{effective_threshold}[/cyan]")
    console.print(f"  Mode      : [yellow]{'DRY RUN' if dry_run else 'LIVE'}[/yellow]")
    
    # 1. Gather all markdown files (skipping .gitkeep)
    note_files = sorted(
        f for f in wiki_dir.glob("**/*.md") if f.name != ".gitkeep"
    )
    
    if len(note_files) < 2:
        console.print("[yellow]Not enough notes (at least 2 required) to perform linking.[/yellow]")
        sys.exit(0)
        
    console.print(f"  Found     : [bold]{len(note_files)}[/bold] notes\n")
    
    # 2. Load all notes and build representations
    posts: List[frontmatter.Post] = []
    representations: List[str] = []
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
        transient=True
    ) as progress:
        task = progress.add_task("Loading notes...", total=len(note_files))
        for file_path in note_files:
            post = frontmatter.load(str(file_path))
            posts.append(post)
            representations.append(_build_note_representation(post))
            progress.advance(task)
            
    # 3. Compute Similarity Matrix
    try:
        similarity_matrix, active_engine = compute_similarity(representations, effective_engine)
    except Exception as exc:
        console.print(f"[red]Error computing similarity matrix: {exc}[/red]")
        sys.exit(1)
        
    # 4. Analyze matches and update notes
    console.print("\nAnalyzing similarity matrix and updating files...")
    
    # Prepare mapping of note index to related notes
    # List of lists, each containing (related_index, score)
    relationships: List[List[Tuple[int, float]]] = [[] for _ in range(len(note_files))]
    
    num_notes = len(note_files)
    total_links_found = 0
    
    for i in range(num_notes):
        for j in range(i + 1, num_notes):
            score = float(similarity_matrix[i, j])
            if score >= effective_threshold:
                relationships[i].append((j, score))
                relationships[j].append((i, score))
                total_links_found += 1
                
    # Update notes
    table = Table(box=box.SIMPLE, show_header=True, header_style="bold magenta")
    table.add_column("Note A", style="cyan")
    table.add_column("Note B", style="cyan")
    table.add_column("Score", justify="right", style="green")
    
    printed_pairs = 0
    for i in range(num_notes):
        # Sort related notes by score descending
        relationships[i].sort(key=lambda x: x[1], reverse=True)
        
        # Build frontmatter list for note i
        related_data: List[Dict[str, Any]] = []
        for rel_idx, score in relationships[i]:
            rel_post = posts[rel_idx]
            rel_slug = note_files[rel_idx].stem
            rel_title = str(rel_post.get("title") or rel_slug)
            rel_cat = str(rel_post.get("para_category") or "")
            
            related_data.append({
                "slug": rel_slug,
                "title": rel_title,
                "score": round(score, 4),
                "para_category": rel_cat
            })
            
            # Print relation to table once (avoid printing A-B and B-A)
            if i < rel_idx:
                title_a = str(posts[i].get("title") or note_files[i].stem)
                title_b = rel_title
                table.add_row(
                    title_a[:35],
                    title_b[:35],
                    f"{int(score * 100)}%"
                )
                printed_pairs += 1
                
        # Write/update file
        _update_file_links(note_files[i], related_data, dry_run)
        
    if printed_pairs > 0:
        console.print(table)
    else:
        console.print("[yellow]No relationships found above the similarity threshold.[/yellow]")
        
    status_color = "green" if not dry_run else "yellow"
    console.print(
        f"\n[{status_color}]"
        f"Completed. Linked {total_links_found} pair(s) of notes."
        f"{' (dry run -- no files updated)' if dry_run else ''}"
        f"[/{status_color}]"
    )

if __name__ == "__main__":
    main()
