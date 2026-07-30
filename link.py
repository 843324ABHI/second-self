# link.py
"""
Semantic embedding + auto-linking pipeline.
Uses sentence-transformers (BAAI/bge-base-en-v1.5) to embed wiki notes,
caches vectors in embeddings/index.pkl, and auto-inserts bidirectional links
between semantically related notes (cosine similarity >= threshold).

Usage:
    python link.py             # incremental (skip unchanged notes)
    python link.py --reindex   # force full re-embedding
"""

import argparse
import hashlib
import pickle
from pathlib import Path

import frontmatter
import numpy as np
from sentence_transformers import SentenceTransformer

from config import (
    EMBED_DIR,
    EMBED_INDEX,
    EMBED_MODEL,
    LINK_THRESHOLD,
    LINK_TOP_K,
    WIKI_DIR,
)

_model = None


def _load_model() -> SentenceTransformer:
    """Lazy load the sentence-transformers model."""
    global _model
    if _model is None:
        print(f"[INFO] Loading embedding model: {EMBED_MODEL}")
        _model = SentenceTransformer(EMBED_MODEL)
    return _model


def _load_index() -> dict:
    """Load cached embedding index from pickle if it exists."""
    if EMBED_INDEX.exists():
        try:
            with open(EMBED_INDEX, "rb") as f:
                return pickle.load(f)
        except Exception as e:
            print(f"[WARN] Failed to load embedding index ({e}). Starting fresh.")
    return {}


def _save_index(index: dict) -> None:
    """Save embedding index dictionary to pickle file."""
    EMBED_DIR.mkdir(parents=True, exist_ok=True)
    with open(EMBED_INDEX, "wb") as f:
        pickle.dump(index, f)


def _checksum(text: str) -> str:
    """Compute MD5 checksum of text to detect note content changes."""
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def build_index(wiki_dir: Path = WIKI_DIR, force: bool = False) -> dict:
    """
    Compute and cache embeddings for all wiki notes.
    Skips notes whose checksum hasn't changed unless force=True.
    Returns full index: {note_id: {'vector': np.ndarray, 'checksum': str, 'title': str}}
    """
    index = {} if force else _load_index()
    notes = list(wiki_dir.rglob("*.md"))

    if not notes:
        print("[INFO] No wiki notes found to embed.")
        return index

    to_embed = []
    texts = []

    for note_path in notes:
        post = frontmatter.load(str(note_path))
        note_id = post.get("id", note_path.stem)
        text = (post.get("summary", "") + " " + (post.content or "")).strip()
        cs = _checksum(text)
        title = (post.get("summary", note_path.stem) or note_path.stem)[:60]

        if not force and note_id in index and index[note_id].get("checksum") == cs:
            continue

        to_embed.append((note_id, cs, title))
        # For BGE note-to-note similarity (symmetric task), encode plain text without prefix
        texts.append(text)

    if to_embed:
        print(f"[INFO] Embedding {len(to_embed)} notes (batch size 32)...")
        model = _load_model()
        vectors = model.encode(texts, batch_size=32, show_progress_bar=True)
        for (note_id, cs, title), vec in zip(to_embed, vectors):
            index[note_id] = {
                "vector": np.array(vec, dtype=np.float32),
                "checksum": cs,
                "title": title,
            }
        _save_index(index)
        print(f"[INFO] Index saved -> {EMBED_INDEX}")
    else:
        print("[INFO] All note embeddings up to date.")

    return index


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two 1D vectors."""
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def find_related(
    note_id: str,
    index: dict,
    threshold: float = LINK_THRESHOLD,
    top_k: int = LINK_TOP_K,
) -> list[dict]:
    """
    Return top-K related notes for a given note_id above the similarity threshold.
    Returns: [{'id': str, 'title': str, 'similarity': float}]
    """
    if note_id not in index:
        return []

    target_vec = index[note_id]["vector"]
    scores = []

    for oid, entry in index.items():
        if oid == note_id:
            continue
        sim = _cosine(target_vec, entry["vector"])
        if sim >= threshold:
            scores.append(
                {
                    "id": oid,
                    "title": entry["title"],
                    "similarity": round(sim, 4),
                }
            )

    return sorted(scores, key=lambda x: x["similarity"], reverse=True)[:top_k]


def _find_path(note_id: str, wiki_dir: Path) -> Path | None:
    """Helper to locate .md file path for a given note ID in wiki_dir."""
    for p in wiki_dir.rglob("*.md"):
        post = frontmatter.load(str(p))
        if post.get("id", p.stem) == note_id or p.stem == note_id:
            return p
    return None


def insert_links(note_path: Path, related: list[dict]) -> None:
    """Merge related note references into note's frontmatter links list without duplicates."""
    post = frontmatter.load(str(note_path))
    existing = post.get("links", [])
    if not isinstance(existing, list):
        existing = []

    ex_ids = {lnk["id"] for lnk in existing if isinstance(lnk, dict) and "id" in lnk}
    modified = False

    for item in related:
        if item["id"] not in ex_ids:
            existing.append(item)
            ex_ids.add(item["id"])
            modified = True

    if modified:
        post["links"] = existing
        note_path.write_text(frontmatter.dumps(post), encoding="utf-8")


def run_linking(wiki_dir: Path = WIKI_DIR, force: bool = False) -> None:
    """
    Full linking pass:
    1. Build / update embedding index
    2. For each note, find semantically related notes
    3. Insert bidirectional links in note frontmatters
    """
    index = build_index(wiki_dir, force=force)
    notes = list(wiki_dir.rglob("*.md"))
    if not notes:
        print("[INFO] No wiki notes found to link.")
        return

    print(f"[INFO] Auto-linking {len(notes)} notes...")
    for note_path in notes:
        post = frontmatter.load(str(note_path))
        note_id = post.get("id", note_path.stem)
        related = find_related(note_id, index)

        if not related:
            continue

        # Forward link
        insert_links(note_path, related)

        # Backward links
        this_title = index.get(note_id, {}).get("title", note_id)
        for rel in related:
            rel_path = _find_path(rel["id"], wiki_dir)
            if rel_path:
                back_link = [
                    {
                        "id": note_id,
                        "title": this_title,
                        "similarity": rel["similarity"],
                    }
                ]
                insert_links(rel_path, back_link)

    print("[DONE] Auto-linking complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Auto-link semantically related wiki notes")
    parser.add_argument("--reindex", action="store_true", help="Force full re-embedding")
    args = parser.parse_args()
    run_linking(force=args.reindex)
