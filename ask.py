# ask.py
"""
RAG-powered Q&A module for SecondSelf.
Uses BGE asymmetric query embedding (with query instruction prefix), cosine retrieval
against stored note vectors in embeddings/index.pkl, context building, and Groq / Llama 3
JSON completion to answer questions based strictly on user's notes.

Usage:
    python ask.py "What notes do I have about climate?"
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import frontmatter
import groq
import numpy as np
from sentence_transformers import SentenceTransformer

from config import (
    BGE_QUERY_INSTR,
    EMBED_INDEX,
    EMBED_MODEL,
    GROQ_API_KEY,
    GROQ_MODEL,
    RAG_MAX_TOKENS,
    RAG_TOP_K,
    WIKI_DIR,
)
from link import _cosine, _load_index, build_index

_model = None


def _get_model() -> SentenceTransformer:
    """Lazy load embedding model."""
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBED_MODEL)
    return _model


def _get_groq_client() -> groq.Groq:
    """Return an authenticated Groq client or raise EnvironmentError if key missing."""
    if not GROQ_API_KEY:
        raise EnvironmentError(
            "GROQ_API_KEY not set. Please set your GROQ_API_KEY in .env file."
        )
    return groq.Groq(api_key=GROQ_API_KEY)


def _embed_question(question: str) -> np.ndarray:
    """Embed question with BGE query instruction prefix for asymmetric retrieval."""
    model = _get_model()
    prompted_text = BGE_QUERY_INSTR + question
    vec = model.encode([prompted_text])[0]
    return np.array(vec, dtype=np.float32)


def _find_note_path(note_id: str, wiki_dir: Path = WIKI_DIR) -> Path | None:
    """Locate .md file path for note_id in wiki_dir."""
    for p in wiki_dir.rglob("*.md"):
        try:
            post = frontmatter.load(str(p))
            if post.get("id", p.stem) == note_id or p.stem == note_id:
                return p
        except Exception:
            continue
    return None


def _retrieve_notes(
    q_embedding: np.ndarray,
    index: dict,
    top_k: int = RAG_TOP_K,
    wiki_dir: Path = WIKI_DIR,
) -> list[dict]:
    """Retrieve top-K notes by cosine similarity and load their full metadata + content."""
    scores = []
    for note_id, entry in index.items():
        sim = _cosine(q_embedding, entry["vector"])
        scores.append((note_id, sim, entry.get("title", note_id)))

    scores.sort(key=lambda x: x[1], reverse=True)
    top_entries = scores[:top_k]

    retrieved = []
    for note_id, sim, title in top_entries:
        path = _find_note_path(note_id, wiki_dir)
        content, category, summary, tags = "", "Archives", title, []
        if path and path.exists():
            try:
                post = frontmatter.load(str(path))
                content = (post.content or "").strip()
                category = post.get("category", "Archives")
                summary = post.get("summary", title)
                tags = post.get("tags", [])
            except Exception:
                pass

        retrieved.append(
            {
                "id": note_id,
                "title": title,
                "similarity": round(float(sim), 4),
                "summary": summary,
                "category": category,
                "tags": tags,
                "content": content,
            }
        )
    return retrieved


def _build_context(notes: list[dict], max_tokens: int = RAG_MAX_TOKENS) -> str:
    """Concatenate retrieved notes into context block respecting character budget (~4 chars per token)."""
    max_chars = max_tokens * 4
    blocks = []
    current_length = 0

    for note in notes:
        excerpt = note["content"][:400]
        block = (
            f"[NOTE id={note['id']} category={note['category']} summary=\"{note['summary']}\"]\n"
            f"{excerpt}\n"
        )
        if current_length + len(block) > max_chars:
            break
        blocks.append(block)
        current_length += len(block)

    return "\n".join(blocks)


_RAG_SYSTEM_PROMPT = """You are SecondSelf, an AI that answers questions using ONLY the user's own knowledge base notes below. Return JSON:
{
  "answer": "...",
  "sources": ["note_id_1", "note_id_2"],
  "confidence": "high|medium|low"
}
If the notes lack sufficient information, state that clearly in the answer and set confidence to "low"."""


def _parse_llm_rag_response(raw_text: str) -> dict:
    """Parse JSON string from Groq LLM with fallback regex extraction."""
    try:
        data = json.loads(raw_text)
    except Exception:
        match = re.search(r"\{.*\}", raw_text, re.DOTALL)
        data = json.loads(match.group()) if match else {}

    answer = str(data.get("answer", "I could not analyze your notes."))
    sources = data.get("sources", [])
    if not isinstance(sources, list):
        sources = []

    confidence = str(data.get("confidence", "low")).lower()
    if confidence not in ["high", "medium", "low"]:
        confidence = "low"

    return {
        "answer": answer,
        "sources": sources,
        "confidence": confidence,
    }


def _call_llm(context: str, question: str, retries: int = 3) -> dict:
    """Send question + retrieved context to Groq LLM with JSON mode and retries."""
    client = _get_groq_client()
    user_prompt = f"User Question: {question}\n\nRetrieved Notes Context:\n{context}"

    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=GROQ_MODEL,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": _RAG_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.2,
            )
            raw_text = resp.choices[0].message.content or ""
            return _parse_llm_rag_response(raw_text)
        except Exception as e:
            if attempt == retries - 1:
                print(f"[WARN] LLM RAG call failed after {retries} attempts: {e}")
                return {
                    "answer": f"An error occurred while querying the AI model: {e}",
                    "sources": [],
                    "confidence": "low",
                }
            wait_time = 2**attempt
            time.sleep(wait_time)

    return {
        "answer": "Failed to get response from AI model.",
        "sources": [],
        "confidence": "low",
    }


def ask(question: str, top_k: int = RAG_TOP_K, wiki_dir: Path = WIKI_DIR) -> dict:
    """
    Main entry point for RAG question answering:
    1. Loads / builds note embedding index
    2. Embeds question with BGE query instruction
    3. Retrieves top_k relevant notes
    4. Constructs context block
    5. Queries Groq LLM for JSON answer
    Returns: {'answer': str, 'sources': list[str], 'confidence': str, 'retrieved_notes': list[dict]}
    """
    index = _load_index()
    if not index:
        index = build_index(wiki_dir)

    if not index:
        return {
            "answer": "No notes found in your SecondSelf knowledge base. Capture some notes first!",
            "sources": [],
            "confidence": "low",
            "retrieved_notes": [],
        }

    q_vec = _embed_question(question)
    retrieved = _retrieve_notes(q_vec, index, top_k=top_k, wiki_dir=wiki_dir)
    context = _build_context(retrieved)
    llm_res = _call_llm(context, question)

    llm_res["retrieved_notes"] = retrieved
    return llm_res


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ask questions to your SecondSelf knowledge base")
    parser.add_argument("question", type=str, help="Question string")
    parser.add_argument("--top_k", type=int, default=RAG_TOP_K, help="Number of notes to retrieve")
    args = parser.parse_args()

    print(f"[INFO] Asking SecondSelf: '{args.question}'...")
    res = ask(args.question, top_k=args.top_k)

    print("\n" + "=" * 50)
    print(f"Confidence: {res['confidence'].upper()}")
    print("=" * 50)
    print(res["answer"])
    print("\nSources:")
    for s in res["sources"]:
        print(f"  - {s}")
