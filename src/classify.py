"""
classify.py — Second Brain Auto-Classification CLI (Phase 2.1)

Reads raw entries from raw/, calls Groq (Llama 3) to classify each note
using the PARA method, and saves enriched markdown to wiki/.

Usage:
    # Classify all unprocessed files
    python src/classify.py

    # Classify a single file
    python src/classify.py --file raw/20260719_...md

    # Preview without writing (dry run)
    python src/classify.py --dry-run

    # Force re-classify already-processed files
    python src/classify.py --reprocess

    # Adjust which model to use
    python src/classify.py --model llama3-70b-8192
"""

import json
import os
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import click
import frontmatter
from dotenv import load_dotenv
from groq import Groq
from groq import APIConnectionError, APIStatusError, RateLimitError
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
from rich.table import Table
from rich.text import Text
from rich import box

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR  = ROOT_DIR / "raw"
WIKI_DIR = ROOT_DIR / "wiki"
WIKI_DIR.mkdir(exist_ok=True)

console = Console()

# ---------------------------------------------------------------------------
# PARA Classification Prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a personal knowledge management assistant specializing in the PARA method.

PARA categories:
- Projects: Active tasks with a defined outcome and deadline (e.g., "write thesis", "launch app")
- Areas: Ongoing responsibilities with no end date (e.g., "health", "career development", "finances")
- Resources: Reference material on topics of interest (e.g., articles, notes, research, how-tos)
- Archives: Inactive or completed items from Projects, Areas, or Resources

Your task: Analyze the provided note and return a JSON object ONLY — no prose, no markdown fences, no explanation.

The JSON must follow this exact schema:
{
  "para_category": "<one of: Projects, Areas, Resources, Archives>",
  "tags": ["<tag1>", "<tag2>", "<tag3>"],
  "summary": "<one concise sentence summarizing the note>",
  "suggested_title": "<a clean, descriptive title (max 60 chars)>"
}

Rules:
- para_category must be exactly one of: Projects, Areas, Resources, Archives
- tags: 2-5 lowercase hyphenated keywords (no spaces, no #)
- summary: one sentence, max 150 chars, no quotes inside
- suggested_title: title-case, max 60 chars
- Return ONLY the JSON object, nothing else
"""

def _build_user_prompt(title: str, source_type: str, body: str) -> str:
    """Build the user message for the LLM."""
    # Trim body to stay within token budget (~2000 chars ≈ 500 tokens)
    body_preview = body[:2000]
    if len(body) > 2000:
        body_preview += "\n\n[...content truncated...]"

    return f"""Classify this note:

Title: {title}
Source type: {source_type}

Content:
{body_preview}"""


# ---------------------------------------------------------------------------
# LLM Classification
# ---------------------------------------------------------------------------

MAX_RETRIES = 3
RETRY_DELAY = 2.0  # seconds between retries


def _parse_classification(raw_response: str) -> dict:
    """
    Extract and validate the JSON classification from the LLM response.
    Handles cases where the model wraps JSON in markdown fences.
    """
    text = raw_response.strip()

    # Strip markdown code fences if present
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"\s*```$", "", text, flags=re.MULTILINE)
    text = text.strip()

    # Find the first {...} block
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object found in response: {text[:200]!r}")

    data = json.loads(match.group())

    # Validate required fields
    valid_categories = {"Projects", "Areas", "Resources", "Archives"}
    if data.get("para_category") not in valid_categories:
        raise ValueError(
            f"Invalid para_category {data.get('para_category')!r}. "
            f"Must be one of: {valid_categories}"
        )
    if not isinstance(data.get("tags"), list) or not data["tags"]:
        raise ValueError("'tags' must be a non-empty list")
    if not data.get("summary"):
        raise ValueError("'summary' must be a non-empty string")
    if not data.get("suggested_title"):
        data["suggested_title"] = None  # Optional — fall back to original

    return data


def classify_note(
    client: Groq,
    title: str,
    source_type: str,
    body: str,
    model: str,
) -> dict:
    """
    Call Groq to classify a note. Retries up to MAX_RETRIES times on bad output.

    Returns a dict with keys: para_category, tags, summary, suggested_title.
    Raises RuntimeError if all retries fail.
    """
    user_msg = _build_user_prompt(title, source_type, body)
    last_error = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": user_msg},
                ],
                temperature=0.1,   # Low temp for deterministic structured output
                max_tokens=512,
            )
            raw_text = response.choices[0].message.content
            if raw_text is None:
                raise ValueError("LLM returned an empty response (content is None).")
            return _parse_classification(raw_text)

        except (ValueError, json.JSONDecodeError) as exc:
            last_error = exc
            if attempt < MAX_RETRIES:
                console.print(
                    f"    [yellow]Attempt {attempt} failed (bad JSON), retrying...[/yellow]"
                )
                time.sleep(RETRY_DELAY)

        except RateLimitError as exc:
            console.print("    [yellow]Rate limited -- waiting 10s...[/yellow]")
            time.sleep(10)
            last_error = exc

        except (APIConnectionError, APIStatusError) as exc:
            raise RuntimeError(f"Groq API error: {exc}") from exc

    raise RuntimeError(
        f"Classification failed after {MAX_RETRIES} attempts. Last error: {last_error}"
    )


# ---------------------------------------------------------------------------
# File I/O
# ---------------------------------------------------------------------------

def _slugify(text: str, max_len: int = 60) -> str:
    """Convert a title to a filesystem-safe slug."""
    text = re.sub(r"[^\w\s-]", "", text).strip()
    text = re.sub(r"[\s_]+", "-", text).lower()
    return text[:max_len].rstrip("-")


def _get_already_classified(wiki_dir: Path) -> set[str]:
    """Return a set of raw_file values already recorded in wiki/."""
    classified: set[str] = set()
    for wiki_file in wiki_dir.glob("**/*.md"):
        if wiki_file.name == ".gitkeep":
            continue
        try:
            post = frontmatter.load(str(wiki_file))
            raw_ref = post.get("raw_file")
            if raw_ref:
                classified.add(str(raw_ref))
        except Exception:
            pass
    return classified


def _write_wiki_entry(
    *,
    raw_post: frontmatter.Post,
    raw_filename: str,
    classification: dict,
    model: str,
    dry_run: bool,
) -> Path | None:
    """
    Merge raw frontmatter with classification data and write to wiki/.
    Returns the output path (or None in dry-run mode).
    """
    original_title = raw_post.get("title", "Untitled")
    final_title: str = str(
        classification.get("suggested_title") or original_title or "Untitled"
    )

    # Build enriched frontmatter
    meta = {
        # Carry over all original fields
        "uuid":         raw_post.get("uuid"),
        "timestamp":    raw_post.get("timestamp"),
        "source_type":  raw_post.get("source_type"),
        "source":       raw_post.get("source"),
        "original_title": original_title,
        "title":        final_title,
        # Classification additions
        "para_category":  classification["para_category"],
        "tags":           classification["tags"],
        "summary":        classification["summary"],
        "classified_at":  datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model":          model,
        "raw_file":       raw_filename,
    }
    # Carry over any extra fields (e.g., url, original_filename)
    skip_keys = set(meta.keys())
    for k, v in raw_post.metadata.items():
        if k not in skip_keys:
            meta[k] = v

    body = raw_post.content.strip()
    post = frontmatter.Post(content=body, **meta)

    if dry_run:
        return None

    slug = _slugify(final_title)
    category = classification["para_category"]
    cat_dir = WIKI_DIR / category
    cat_dir.mkdir(exist_ok=True)
    output_path = cat_dir / f"{slug}.md"

    # Avoid collisions by checking if the existing file belongs to a different note
    if output_path.exists():
        try:
            existing_post = frontmatter.load(str(output_path))
            existing_uuid = existing_post.get("uuid")
            current_uuid = raw_post.get("uuid")
            if existing_uuid and current_uuid and str(existing_uuid) != str(current_uuid):
                short_id = str(current_uuid)[:8]
                output_path = cat_dir / f"{slug}-{short_id}.md"
        except Exception:
            short_id = str(raw_post.get("uuid", ""))[:8]
            output_path = cat_dir / f"{slug}-{short_id}.md"

    with output_path.open("w", encoding="utf-8") as fh:
        fh.write(frontmatter.dumps(post))

    return output_path


# ---------------------------------------------------------------------------
# Rich output helpers
# ---------------------------------------------------------------------------

PARA_COLORS = {
    "Projects":  "bright_blue",
    "Areas":     "bright_green",
    "Resources": "bright_yellow",
    "Archives":  "dim white",
}


def _print_classification_result(
    raw_filename: str,
    classification: dict,
    wiki_path: Path | None,
    dry_run: bool,
) -> None:
    """Print a compact summary of one classification result."""
    cat   = classification["para_category"]
    color = PARA_COLORS.get(cat, "white")
    tags  = ", ".join(f"#{t}" for t in classification["tags"])
    dest  = "[dim]dry-run[/dim]" if dry_run or wiki_path is None else f"[green]{wiki_path.name}[/green]"

    console.print(
        f"  [{color}]{cat:<10}[/{color}] "
        f"[cyan]{str(classification.get('suggested_title') or '')[:50]}[/cyan]\n"
        f"             [dim]{classification['summary'][:90]}[/dim]\n"
        f"             [dim magenta]{tags}[/dim magenta]  →  {dest}"
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

@click.command()
@click.option(
    "--file", "-f", "single_file",
    default=None,
    type=click.Path(exists=True, dir_okay=False, readable=True),
    help="Classify a single raw file instead of the full raw/ directory.",
)
@click.option(
    "--dry-run", is_flag=True, default=False,
    help="Print classification results without writing to wiki/.",
)
@click.option(
    "--reprocess", is_flag=True, default=False,
    help="Re-classify files that have already been processed.",
)
@click.option(
    "--model", default=None,
    help="Groq model to use (default: from GROQ_MODEL env var or llama3-8b-8192).",
)
def main(single_file: str | None, dry_run: bool, reprocess: bool, model: str | None):
    """
    Classify raw notes using the PARA method via Groq LLM.

    Reads from raw/, classifies each note, and writes enriched markdown to wiki/.
    """
    # ── Banner ─────────────────────────────────────────────────────────────
    console.rule("[bold cyan]Second Brain -- Auto-Classification (Phase 2.1)[/bold cyan]")

    # ── API Key check ───────────────────────────────────────────────────────
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key or api_key == "your_groq_api_key_here":
        console.print(
            Panel(
                "[red]GROQ_API_KEY is not set.[/red]\n\n"
                "1. Get a free key at [link=https://console.groq.com]https://console.groq.com[/link]\n"
                "2. Copy .env.example to .env\n"
                "3. Set GROQ_API_KEY=your_key_here",
                title="[red]Missing API Key[/red]",
                border_style="red",
            )
        )
        sys.exit(1)

    effective_model: str = model or os.getenv("GROQ_MODEL") or "llama-3.1-8b-instant"
    client = Groq(api_key=api_key)

    console.print(f"  Model   : [cyan]{effective_model}[/cyan]")
    console.print(f"  Mode    : [yellow]{'DRY RUN' if dry_run else 'LIVE'}[/yellow]")
    console.print()

    # ── Collect files to process ────────────────────────────────────────────
    if single_file:
        raw_files = [Path(single_file).resolve()]
    else:
        raw_files = sorted(
            f for f in RAW_DIR.glob("*.md") if f.name != ".gitkeep"
        )

    if not raw_files:
        console.print("[yellow]No raw files found. Run capture.py first.[/yellow]")
        sys.exit(0)

    # Skip already-classified unless --reprocess
    if not reprocess and not single_file:
        already_done = _get_already_classified(WIKI_DIR)
        skippable = [f for f in raw_files if f.name in already_done]
        raw_files  = [f for f in raw_files if f.name not in already_done]

        if skippable:
            console.print(
                f"  Skipping [dim]{len(skippable)}[/dim] already-classified file(s). "
                f"Use [cyan]--reprocess[/cyan] to override.\n"
            )

    if not raw_files:
        console.print("[green]All files already classified. Nothing to do.[/green]")
        sys.exit(0)

    console.print(f"  Files to process: [bold]{len(raw_files)}[/bold]\n")

    # ── Process files ───────────────────────────────────────────────────────
    results:          list[dict] = []
    para_categories:  list[str]  = []
    successes = 0
    failures  = 0

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
        transient=True,
    ) as progress:
        task = progress.add_task("Classifying...", total=len(raw_files))

        for raw_path in raw_files:
            progress.update(task, description=f"[cyan]{raw_path.name[:50]}[/cyan]")

            try:
                raw_post = frontmatter.load(str(raw_path))
            except Exception as exc:
                console.print(f"  [red]SKIP[/red] {raw_path.name}: Cannot parse frontmatter — {exc}")
                failures += 1
                progress.advance(task)
                continue

            title       = str(raw_post.get("title", raw_path.stem))
            source_type = str(raw_post.get("source_type", "text"))
            body        = raw_post.content

            try:
                classification = classify_note(
                    client=client,
                    title=title,
                    source_type=source_type,
                    body=body,
                    model=effective_model,
                )
            except RuntimeError as exc:
                console.print(f"  [red]FAIL[/red] {raw_path.name}: {exc}")
                failures += 1
                progress.advance(task)
                continue

            wiki_path = _write_wiki_entry(
                raw_post=raw_post,
                raw_filename=raw_path.name,
                classification=classification,
                model=effective_model,
                dry_run=dry_run,
            )

            _print_classification_result(
                raw_path.name, classification, wiki_path, dry_run
            )
            results.append({"raw": raw_path.name, "wiki": wiki_path, "classification": classification})
            para_categories.append(classification["para_category"])
            successes += 1
            progress.advance(task)

    # ── Summary table ────────────────────────────────────────────────────────
    console.print()
    console.rule("[bold]Summary[/bold]")

    para_counts = Counter(para_categories)

    table = Table(box=box.SIMPLE, show_header=True, header_style="bold magenta")
    table.add_column("PARA Category", style="cyan")
    table.add_column("Count", justify="right")

    for cat in ["Projects", "Areas", "Resources", "Archives"]:
        count = para_counts.get(cat, 0)
        color = PARA_COLORS.get(cat, "white")
        table.add_row(f"[{color}]{cat}[/{color}]", str(count))

    console.print(table)

    status_color = "green" if failures == 0 else "yellow"
    console.print(
        f"[{status_color}]"
        f"Processed {successes}/{len(raw_files)} files successfully"
        f"{' (dry run — nothing written)' if dry_run else f', {successes} notes saved to wiki/'}"
        f"[/{status_color}]"
    )
    if failures:
        console.print(f"[red]{failures} file(s) failed — see errors above.[/red]")

    sys.exit(0 if failures == 0 else 1)


if __name__ == "__main__":
    main()
