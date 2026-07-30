# capture.py
"""
Universal capture script for SecondSelf.
Takes any text note, URL, or local file path and saves it to raw/ with:
- a unique UUID v4 ID
- an ISO-8601 UTC timestamp
- type metadata (note, url, or file)
- source metadata (cli or ui)
"""

import re
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import frontmatter

from config import RAW_DIR

_URL_RE = re.compile(r"^https?://\S+$")


def _detect_type(content: str) -> str:
    """Detect if content is a URL, existing local file, or plain text note."""
    if _URL_RE.match(content.strip()):
        return "url"
    p = Path(content.strip())
    if p.exists() and p.is_file():
        return "file"
    return "note"


def _build_body(content: str, input_type: str) -> str:
    """Build markdown body based on input type."""
    if input_type == "url":
        return f"URL: {content.strip()}\n"
    if input_type == "file":
        try:
            return Path(content.strip()).read_text(encoding="utf-8", errors="replace")
        except Exception as e:
            return f"[File could not be read: {e}]\n"
    return content


def capture(content: str, source: str = "cli") -> Path:
    """
    Capture content into raw/. Returns path to the saved file.

    Args:
        content: Plain text note, URL, or local file path.
        source: 'cli' or 'ui'

    Returns:
        Path object pointing to raw/{id}.md
    """
    capture_id = str(uuid.uuid4())
    timestamp = datetime.now(timezone.utc).isoformat()
    itype = _detect_type(content)
    body = _build_body(content, itype)
    meta = {
        "id": capture_id,
        "timestamp": timestamp,
        "type": itype,
        "source": source,
    }
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    post = frontmatter.Post(body, **meta)
    out = RAW_DIR / f"{capture_id}.md"
    out.write_text(frontmatter.dumps(post), encoding="utf-8")
    return out


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python capture.py <note|url|filepath>")
        sys.exit(1)
    saved = capture(" ".join(sys.argv[1:]))
    print(f"[OK] Captured -> {saved}")
