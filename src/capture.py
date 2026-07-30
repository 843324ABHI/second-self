"""
capture.py — Second Brain Ingestion CLI (Phase 1)

Usage:
    python src/capture.py note "Your text note here"
    python src/capture.py url  "https://example.com/article"
    python src/capture.py file "path/to/document.pdf"
"""

import uuid
import sys
import re
from pathlib import Path
from datetime import datetime, timezone

import click
import frontmatter
import requests
import yaml
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from rich import box

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "raw"
RAW_DIR.mkdir(exist_ok=True)

console = Console()

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _short_uuid() -> str:
    """Return the first 8 characters of a UUID4."""
    return str(uuid.uuid4())[:8]


def _now_iso() -> str:
    """Return the current UTC time as an ISO 8601 string."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _now_filename_safe() -> str:
    """Return a filesystem-safe timestamp string (local time)."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _sanitize_title(title: str, max_len: int = 60) -> str:
    """Strip non-alphanumeric chars and truncate for use in filenames."""
    clean = re.sub(r"[^\w\s-]", "", title).strip()
    clean = re.sub(r"[\s_]+", "_", clean)
    return clean[:max_len]


def _build_output_path(title: str) -> Path:
    """Construct the destination file path inside raw/."""
    ts = _now_filename_safe()
    uid = _short_uuid()
    slug = _sanitize_title(title) or "untitled"
    return RAW_DIR / f"{ts}_{uid}_{slug}.md"


def _write_entry(
    *,
    title: str,
    source_type: str,
    source: str,
    body: str,
    extra_meta: dict | None = None,
) -> Path:
    """
    Build a markdown file with YAML frontmatter and write it to raw/.

    Returns the path of the created file.
    """
    entry_uuid = str(uuid.uuid4())
    timestamp = _now_iso()

    metadata: dict = {
        "uuid": entry_uuid,
        "timestamp": timestamp,
        "source_type": source_type,
        "source": source,
        "title": title,
    }
    if extra_meta:
        metadata.update(extra_meta)

    post = frontmatter.Post(content=body, **metadata)
    output_path = _build_output_path(title)

    with output_path.open("w", encoding="utf-8") as fh:
        fh.write(frontmatter.dumps(post))

    return output_path


def _print_success(output_path: Path, source_type: str, title: str, body: str) -> None:
    """Render a rich success panel to the terminal."""
    preview = body[:200].replace("\n", " ").strip()
    if len(body) > 200:
        preview += "…"

    summary = Text()
    summary.append("  Type    : ", style="bold cyan")
    summary.append(f"{source_type}\n", style="white")
    summary.append("  Title   : ", style="bold cyan")
    summary.append(f"{title}\n", style="white")
    summary.append("  Saved   : ", style="bold cyan")
    summary.append(f"{output_path.relative_to(ROOT_DIR)}\n", style="green")
    summary.append("  Preview : ", style="bold cyan")
    summary.append(preview, style="dim white")

    console.print(
        Panel(
            summary,
            title="[bold green]✓ Captured Successfully[/bold green]",
            box=box.ROUNDED,
            border_style="green",
            padding=(1, 2),
        )
    )


# ---------------------------------------------------------------------------
# URL Fetching
# ---------------------------------------------------------------------------

REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/125.0.0.0 Safari/537.36"
    )
}
REQUEST_TIMEOUT = 15  # seconds


def _fetch_url(url: str) -> tuple[str, str]:
    """
    Fetch a URL and return (title, body_text).

    Raises click.ClickException on failure.
    """
    console.print(f"[cyan]Fetching URL:[/cyan] {url}")
    try:
        response = requests.get(url, headers=REQUEST_HEADERS, timeout=REQUEST_TIMEOUT)
        response.raise_for_status()
    except requests.exceptions.Timeout:
        raise click.ClickException(f"Request timed out after {REQUEST_TIMEOUT}s: {url}")
    except requests.exceptions.ConnectionError:
        raise click.ClickException(f"Could not connect to: {url}")
    except requests.exceptions.HTTPError as exc:
        raise click.ClickException(f"HTTP error {exc.response.status_code}: {url}")
    except requests.exceptions.RequestException as exc:
        raise click.ClickException(f"Request failed: {exc}")

    soup = BeautifulSoup(response.text, "html.parser")

    # Extract title
    title_tag = soup.find("title")
    title = title_tag.get_text(strip=True) if title_tag else url

    # Remove script / style / nav noise
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()

    # Try <article> first, fall back to <body>
    content_node = soup.find("article") or soup.find("main") or soup.find("body")
    body_text = content_node.get_text(separator="\n", strip=True) if content_node else ""

    # Normalise whitespace: collapse 3+ blank lines into 2
    body_text = re.sub(r"\n{3,}", "\n\n", body_text).strip()

    return title, body_text


# ---------------------------------------------------------------------------
# PDF Extraction
# ---------------------------------------------------------------------------


def _extract_pdf(file_path: Path) -> str:
    """Extract plain text from a PDF using pypdf (pure Python)."""
    try:
        from pypdf import PdfReader
    except ImportError:
        raise click.ClickException(
            "pypdf is not installed. Run: pip install pypdf"
        )

    reader = PdfReader(str(file_path))
    pages_text = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages_text.append(text)
    return "\n\n".join(pages_text).strip()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


@click.group()
def cli():
    """
    \b
    🧠 Second Brain — Capture CLI
    ─────────────────────────────
    Capture text notes, URLs, or files into your knowledge base.
    """


# ── note ──────────────────────────────────────────────────────────────────

@cli.command("note")
@click.argument("text", required=False)
@click.option("--title", "-t", default=None, help="Custom title for the note.")
def capture_note(text: str | None, title: str | None):
    """Capture a plain-text NOTE.

    \b
    Examples:
        python src/capture.py note "My insight about knowledge graphs"
        python src/capture.py note  # opens interactive prompt
    """
    if not text:
        console.print("[yellow]Enter your note (press Enter twice to finish):[/yellow]")
        lines = []
        blank_count = 0
        while True:
            try:
                line = input()
            except EOFError:
                break
            if line == "":
                blank_count += 1
                if blank_count >= 2:
                    break
                lines.append("")
            else:
                blank_count = 0
                lines.append(line)
        text = "\n".join(lines).strip()
        if not text:
            raise click.ClickException("No text provided.")

    derived_title = title or (text[:60].strip() + ("…" if len(text) > 60 else ""))
    output_path = _write_entry(
        title=derived_title,
        source_type="text",
        source="cli-input",
        body=text,
    )
    _print_success(output_path, "text", derived_title, text)


# ── url ───────────────────────────────────────────────────────────────────

@cli.command("url")
@click.argument("url")
@click.option("--title", "-t", default=None, help="Override the page title.")
def capture_url(url: str, title: str | None):
    """Capture a URL — fetches title and readable content.

    \b
    Examples:
        python src/capture.py url "https://en.wikipedia.org/wiki/Zettelkasten"
    """
    fetched_title, body = _fetch_url(url)
    final_title = title or fetched_title

    body_with_source = f"> **Source:** {url}\n\n{body}"

    output_path = _write_entry(
        title=final_title,
        source_type="url",
        source=url,
        body=body_with_source,
        extra_meta={"url": url},
    )
    _print_success(output_path, "url", final_title, body)


# ── file ──────────────────────────────────────────────────────────────────

SUPPORTED_EXTENSIONS = {".txt", ".md", ".markdown", ".pdf"}


@cli.command("file")
@click.argument("file_path", type=click.Path(exists=True, dir_okay=False, readable=True))
@click.option("--title", "-t", default=None, help="Override the title (default: filename).")
def capture_file(file_path: str, title: str | None):
    """Capture a FILE (.txt, .md, .pdf).

    \b
    Examples:
        python src/capture.py file "docs/architecture_plan.md"
        python src/capture.py file "report.pdf"
    """
    path = Path(file_path).resolve()
    ext = path.suffix.lower()

    if ext not in SUPPORTED_EXTENSIONS:
        raise click.ClickException(
            f"Unsupported file type: '{ext}'. "
            f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    console.print(f"[cyan]Reading file:[/cyan] {path}")

    if ext == ".pdf":
        body = _extract_pdf(path)
    else:
        body = path.read_text(encoding="utf-8", errors="replace").strip()

    final_title = title or path.stem.replace("_", " ").replace("-", " ").title()
    body_with_source = f"> **Source file:** `{path.name}`\n\n{body}"

    output_path = _write_entry(
        title=final_title,
        source_type="file",
        source=str(path),
        body=body_with_source,
        extra_meta={
            "original_filename": path.name,
            "file_extension": ext,
        },
    )
    _print_success(output_path, "file", final_title, body)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    cli()
