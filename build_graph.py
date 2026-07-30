# build_graph.py
import json
from datetime import datetime, timezone
from pathlib import Path
import frontmatter

from config import GRAPH_PATH, WIKI_DIR


def build_nodes(wiki_dir: Path = WIKI_DIR) -> list[dict]:
    """Extract nodes (notes) from markdown files in wiki_dir."""
    nodes = []
    for note_path in wiki_dir.rglob("*.md"):
        post = frontmatter.load(str(note_path))
        nodes.append(
            {
                "id": post.get("id", note_path.stem),
                "label": post.get("summary", note_path.stem)[:50],
                "category": post.get("category", "Archives"),
                "tags": post.get("tags", []),
                "timestamp": post.get("timestamp", ""),
                "content_preview": (post.content or "").strip()[:200].replace("\n", " "),
            }
        )
    return nodes


def build_edges(wiki_dir: Path = WIKI_DIR) -> list[dict]:
    """Extract semantic edges (links) from markdown frontmatter in wiki_dir."""
    seen = set()
    edges = []
    for note_path in wiki_dir.rglob("*.md"):
        post = frontmatter.load(str(note_path))
        from_id = post.get("id", note_path.stem)
        for lnk in post.get("links", []):
            if not isinstance(lnk, dict):
                continue
            to_id = lnk.get("id", "")
            if not to_id or to_id == from_id:
                continue
            key = tuple(sorted([from_id, to_id]))
            if key in seen:
                continue
            seen.add(key)
            edges.append(
                {
                    "from": from_id,
                    "to": to_id,
                    "similarity": round(float(lnk.get("similarity", 0)), 4),
                    "type": "semantic",
                }
            )
    return edges


def export_graph(nodes: list[dict], edges: list[dict], output: Path = GRAPH_PATH) -> None:
    """Export nodes, edges, and metadata to JSON file."""
    graph = {
        "nodes": nodes,
        "edges": edges,
        "metadata": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "total_nodes": len(nodes),
            "total_edges": len(edges),
        },
    }
    output.write_text(json.dumps(graph, indent=2), encoding="utf-8")
    print(f"[OK] {len(nodes)} nodes, {len(edges)} edges -> {output}")


if __name__ == "__main__":
    export_graph(build_nodes(), build_edges())
