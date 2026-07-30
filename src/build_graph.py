"""
build_graph.py — Second Brain Graph Data Generator (Phase 3.1)

Parses all markdown files in wiki/, extracts nodes (notes) and edges (links),
and serializes the network structure into graph.json.
"""

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Set

import click
import frontmatter
from dotenv import load_dotenv
from rich.console import Console
from rich.progress import track

console = Console()

load_dotenv()
ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_WIKI_DIR = ROOT_DIR / "wiki"
DEFAULT_OUTPUT = ROOT_DIR / "graph.json"

@click.command()
@click.option(
    "--wiki-dir",
    type=click.Path(exists=True, file_okay=False, dir_okay=True, path_type=Path),
    default=DEFAULT_WIKI_DIR,
    help="Path to the wiki directory.",
)
@click.option(
    "--output", "-o",
    type=click.Path(file_okay=True, dir_okay=False, path_type=Path),
    default=DEFAULT_OUTPUT,
    help="Output JSON file path.",
)
def main(wiki_dir: Path, output: Path) -> None:
    """
    Generate graph data from wiki notes for visualization.
    """
    console.rule("[bold cyan]Second Brain -- Graph Data Generation (Phase 3.1)[/bold cyan]")
    
    console.print(f"  Wiki Dir : [cyan]{wiki_dir.resolve()}[/cyan]")
    console.print(f"  Output   : [cyan]{output.resolve()}[/cyan]")
    
    note_files = sorted(
        f for f in wiki_dir.glob("**/*.md") if f.name != ".gitkeep"
    )
    
    if not note_files:
        console.print("[yellow]No markdown files found in wiki directory.[/yellow]")
        return
        
    console.print(f"  Found    : [bold]{len(note_files)}[/bold] notes\n")
    
    nodes = []
    edges = []
    slug_to_id = {}
    
    # 1. Parse nodes
    # We will use the file's stem (slug) as the node ID.
    posts = {}
    for file_path in track(note_files, description="Parsing nodes..."):
        try:
            post = frontmatter.load(str(file_path))
            node_id = file_path.stem
            slug_to_id[node_id] = node_id
            posts[file_path] = post
            
            # Extract tags safely
            tags = post.get("tags", [])
            if isinstance(tags, str):
                tags = [tags]
            
            node = {
                "id": node_id,
                "label": post.get("title") or node_id,
                "group": post.get("para_category", "Unknown"),
                "path": str(file_path.relative_to(wiki_dir).as_posix()),
                "tags": tags
            }
            nodes.append(node)
        except Exception as e:
            console.print(f"[red]Error parsing {file_path}: {e}[/red]")
            
    # 2. Parse edges
    # We'll use a regex to find markdown links in the content.
    # [Text](Target)
    link_pattern = re.compile(r'\[([^\]]+)\]\(([^)]+)\)')
    
    edge_set = set() # To prevent duplicate edges (source, target)
    
    for file_path, post in track(posts.items(), description="Extracting edges..."):
        source_id = file_path.stem
        content = post.content or ""
        
        matches = link_pattern.findall(content)
        for link_text, link_target in matches:
            # Clean up target, e.g. "path/to/file.md"
            # Remove any trailing anchor links
            link_target = link_target.split('#')[0]
            
            # Ignore external HTTP links or empty targets
            if link_target.startswith("http") or not link_target.endswith(".md"):
                continue
                
            # Attempt to resolve the link relative to the current file
            target_path = (file_path.parent / link_target).resolve()
            
            # Check if this resolves to a known markdown file
            try:
                # Is it inside wiki_dir?
                target_path.relative_to(wiki_dir.resolve())
            except ValueError:
                continue
                
            target_id = target_path.stem
            if target_id in slug_to_id:
                # Add edge if not already exists (and prevent self loops just in case)
                if source_id != target_id:
                    edge_tuple = (source_id, target_id)
                    if edge_tuple not in edge_set:
                        edge_set.add(edge_tuple)
                        edges.append({
                            "source": source_id,
                            "target": target_id
                        })

    graph_data = {
        "nodes": nodes,
        "edges": edges
    }
    
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        json.dump(graph_data, f, indent=2, ensure_ascii=False)
        
    console.print(f"\n[green]Successfully generated graph data![/green]")
    console.print(f"  Nodes: {len(nodes)}")
    console.print(f"  Edges: {len(edges)}")
    console.print(f"  Saved to: {output}")

if __name__ == "__main__":
    main()
