# classify.py
"""
Auto-classification pipeline using Groq / Llama 3 (PARA Method).
Reads raw captures from raw/ -> classifies into Projects, Areas, Resources, Archives ->
saves structured notes into wiki/{category}/{id}.md with YAML frontmatter.

Usage:
    python classify.py                  # classifies all unprocessed raw captures
    python classify.py --file raw/x.md  # classifies a single file
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import frontmatter
import groq

from config import GROQ_API_KEY, GROQ_MODEL, PARA_CATEGORIES, RAW_DIR, WIKI_DIR


def _get_client() -> groq.Groq:
    """Return an authenticated Groq client or raise EnvironmentError if API key missing."""
    if not GROQ_API_KEY:
        raise EnvironmentError(
            "GROQ_API_KEY not set. Please set your GROQ_API_KEY in .env file."
        )
    return groq.Groq(api_key=GROQ_API_KEY)


_SYSTEM_PROMPT = """You are an expert knowledge organizer using the PARA method.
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
- tags: 2-5 lowercase, hyphenated keywords"""


def _call_llm(content: str, retries: int = 3) -> dict:
    """Call Groq API with retry + exponential backoff. Returns parsed dict metadata."""
    client = _get_client()
    truncated = content[:3000]

    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=GROQ_MODEL,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": f"Note:\n{truncated}"},
                ],
                temperature=0.1,
            )
            raw_text = resp.choices[0].message.content or ""
            return _parse_llm_response(raw_text)
        except Exception as e:
            if attempt == retries - 1:
                print(f"[WARN] LLM classification failed after {retries} attempts: {e}")
                return _fallback_classification(content)
            wait_time = 2**attempt
            print(f"[RETRY] Attempt {attempt+1} failed ({e}), waiting {wait_time}s...")
            time.sleep(wait_time)

    return _fallback_classification(content)


def _parse_llm_response(raw: str) -> dict:
    """Parse JSON string from LLM, validate category and format tags/summary."""
    try:
        data = json.loads(raw)
    except Exception:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        data = json.loads(match.group()) if match else {}

    category = data.get("category", "Archives")
    if category not in PARA_CATEGORIES:
        category = "Archives"

    tags = data.get("tags", [])
    if not isinstance(tags, list):
        tags = []

    summary = str(data.get("summary", ""))[:120]
    return {"category": category, "tags": tags, "summary": summary}


def _fallback_classification(content: str) -> dict:
    """Return fallback metadata if classification fails."""
    clean_summary = content[:80].replace("\n", " ").strip() + "..."
    return {
        "category": "Archives",
        "tags": [],
        "summary": clean_summary,
    }


def _write_wiki(raw_path: Path, meta: dict) -> Path:
    """Merge classification metadata into frontmatter and save to wiki/{category}/{id}.md."""
    post = frontmatter.load(str(raw_path))
    post["category"] = meta["category"]
    post["tags"] = meta["tags"]
    post["summary"] = meta["summary"]
    post["links"] = []

    cat_dir = WIKI_DIR / meta["category"]
    cat_dir.mkdir(parents=True, exist_ok=True)
    out_path = cat_dir / raw_path.name

    out_path.write_text(frontmatter.dumps(post), encoding="utf-8")
    return out_path


def classify(raw_path: Path) -> Path:
    """Classify a single raw note file and write to wiki/."""
    post = frontmatter.load(str(raw_path))
    meta = _call_llm(post.content or "")
    return _write_wiki(raw_path, meta)


def classify_all(raw_dir: Path = RAW_DIR, wiki_dir: Path = WIKI_DIR) -> list[Path]:
    """Classify all unprocessed raw notes that don't exist in wiki/ yet."""
    existing_ids = {p.stem for p in wiki_dir.rglob("*.md")}
    to_classify = [p for p in raw_dir.glob("*.md") if p.stem not in existing_ids]

    results = []
    for i, raw_path in enumerate(to_classify):
        print(f"[{i+1}/{len(to_classify)}] Classifying {raw_path.name}...")
        wiki_path = classify(raw_path)
        print(f"  -> {wiki_path}")
        results.append(wiki_path)
        time.sleep(2)  # Groq free tier rate limit buffer

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Classify raw captures using Groq (PARA Method)")
    parser.add_argument("--file", type=Path, help="Single raw markdown file to classify")
    args = parser.parse_args()

    if args.file:
        if not args.file.exists():
            print(f"[ERROR] File not found: {args.file}")
            sys.exit(1)
        wiki = classify(args.file)
        print(f"[OK] Classified -> {wiki}")
    else:
        results = classify_all()
        print(f"[OK] Classified {len(results)} notes.")
