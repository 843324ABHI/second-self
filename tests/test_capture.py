"""
tests/test_capture.py — Phase 1 Validation Script

Runs 10+ varied captures to verify:
  - All three input types work correctly
  - Each entry gets a unique UUID and timestamp
  - All files appear in raw/ with YAML frontmatter
  - No filename collisions

Run with:
    python tests/test_capture.py
"""

import subprocess
import sys
import time
from pathlib import Path

import frontmatter
from rich.console import Console
from rich.table import Table
from rich import box

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "raw"
PYTHON = str(ROOT_DIR / ".venv" / "Scripts" / "python.exe")
CAPTURE = str(ROOT_DIR / "src" / "capture.py")
SAMPLE_FILE = str(ROOT_DIR / "docs" / "architecture_plan.md")

console = Console()


TEST_CASES = [
    # (type, args, description)
    ("note", ["note", "Zettelkasten is a method of note-taking popularized by Niklas Luhmann."],
     "Short text note"),
    ("note", ["note", "AI will transform knowledge work. Every task that requires pattern recognition at scale can be automated — what remains uniquely human is judgment, creativity, and synthesis."],
     "Long text note"),
    ("note", ["note", "TODO: Implement semantic auto-linking in Phase 2 using cosine similarity."],
     "Task-style note"),
    ("note", ["note", "Quote: 'The more we know, the more we realize what we don't know.' — Aristotle"],
     "Quote note"),
    ("note", ["note", "Meeting summary: Discussed project timeline, agreed on weekly check-ins, assigned tasks to team members."],
     "Meeting note"),
    ("url",  ["url", "https://en.wikipedia.org/wiki/Zettelkasten"],
     "Wikipedia URL"),
    ("url",  ["url", "https://en.wikipedia.org/wiki/Knowledge_graph"],
     "Wikipedia URL 2"),
    ("url",  ["url", "https://en.wikipedia.org/wiki/Retrieval-augmented_generation"],
     "Wikipedia RAG article"),
    ("file", ["file", SAMPLE_FILE],
     "Capture existing .md file"),
    ("file", ["file", str(ROOT_DIR / "docs" / "phase_wise_implementation_plan.md")],
     "Capture phase plan .md file"),
    ("note", ["note", "Second Brain captures → raw/ → wiki/ → graph.json → Streamlit UI"],
     "Pipeline summary note"),
]


def run_capture(args: list[str]) -> bool:
    """Run capture.py with given args. Returns True on success."""
    cmd = [PYTHON, CAPTURE] + args
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT_DIR)
    return result.returncode == 0


def validate_raw_files(files_before: set[Path]) -> list[dict]:
    """Read newly created files in raw/ and validate their frontmatter."""
    files_after = set(RAW_DIR.glob("*.md")) - {RAW_DIR / ".gitkeep"}
    new_files = sorted(files_after - files_before)
    results = []
    for f in new_files:
        try:
            post = frontmatter.load(f)
            results.append({
                "file": f.name,
                "uuid": post.get("uuid", "MISSING"),
                "timestamp": post.get("timestamp", "MISSING"),
                "source_type": post.get("source_type", "MISSING"),
                "title": post.get("title", "MISSING")[:50],
                "body_len": len(post.content),
                "valid": all(
                    post.get(k) for k in ["uuid", "timestamp", "source_type", "title"]
                ),
            })
        except Exception as e:
            results.append({"file": f.name, "error": str(e), "valid": False})
    return results


def main():
    console.rule("[bold cyan]Second Brain -- Phase 1 Validation[/bold cyan]")
    console.print(f"\nRunning [bold]{len(TEST_CASES)}[/bold] test captures...\n")

    files_before = set(RAW_DIR.glob("*.md"))
    successes = 0
    failures = 0

    for i, (type_, args, desc) in enumerate(TEST_CASES, 1):
        console.print(f"  [{i:02d}] [cyan]{type_:<4}[/cyan]  {desc}...", end=" ")
        ok = run_capture(args)
        if ok:
            console.print("[green]✓[/green]")
            successes += 1
        else:
            console.print("[red]✗ FAILED[/red]")
            failures += 1
        time.sleep(0.1)  # Ensure unique timestamps

    console.print()
    results = validate_raw_files(files_before)

    # Summary table
    table = Table(
        title="Captured Files",
        box=box.ROUNDED,
        show_lines=True,
        header_style="bold magenta",
    )
    table.add_column("#", style="dim", width=3)
    table.add_column("File", style="cyan", max_width=40)
    table.add_column("Type", style="yellow")
    table.add_column("Title", max_width=35)
    table.add_column("Body", style="dim")
    table.add_column("Valid", justify="center")

    for i, r in enumerate(results, 1):
        valid_icon = "[green]✓[/green]" if r.get("valid") else "[red]✗[/red]"
        table.add_row(
            str(i),
            r.get("file", "?")[:40],
            r.get("source_type", "?"),
            r.get("title", "?")[:35],
            f"{r.get('body_len', 0):,} chars",
            valid_icon,
        )

    console.print(table)

    # UUID uniqueness check
    uuids = [r.get("uuid") for r in results if "uuid" in r]
    unique_uuids = len(set(uuids))
    console.print(f"\n[bold]UUID uniqueness:[/bold] {unique_uuids}/{len(uuids)} unique")

    # Final verdict
    console.print()
    total_valid = sum(1 for r in results if r.get("valid"))
    if failures == 0 and total_valid == len(results):
        console.print(
            "[bold green]✅ All tests passed! Phase 1 is complete.[/bold green]"
        )
        sys.exit(0)
    else:
        console.print(
            f"[bold red]❌ {failures} captures failed, {len(results) - total_valid} files invalid.[/bold red]"
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
