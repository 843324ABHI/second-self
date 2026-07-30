# tests/test_build_graph.py
"""
Unit tests for build_graph.py module.
"""

import json
import frontmatter
import pytest

from build_graph import build_edges, build_nodes, export_graph


def test_build_nodes(tmp_path):
    wiki_dir = tmp_path / "wiki"
    cat_dir = wiki_dir / "Resources"
    cat_dir.mkdir(parents=True)

    post = frontmatter.Post(
        "Content body line 1\nLine 2",
        id="note-1",
        summary="Test Note Summary",
        category="Resources",
        tags=["test", "unit"],
        timestamp="2026-07-30T12:00:00Z",
    )
    (cat_dir / "note-1.md").write_text(frontmatter.dumps(post), encoding="utf-8")

    nodes = build_nodes(wiki_dir)
    assert len(nodes) == 1
    node = nodes[0]
    assert node["id"] == "note-1"
    assert node["label"] == "Test Note Summary"
    assert node["category"] == "Resources"
    assert node["tags"] == ["test", "unit"]
    assert node["timestamp"] == "2026-07-30T12:00:00Z"
    assert "Content body line 1" in node["content_preview"]


def test_build_edges_and_deduplication(tmp_path):
    wiki_dir = tmp_path / "wiki"
    cat_dir = wiki_dir / "Projects"
    cat_dir.mkdir(parents=True)

    post_a = frontmatter.Post(
        "Note A",
        id="a",
        links=[{"id": "b", "similarity": 0.85432}, "invalid_link"],
    )
    post_b = frontmatter.Post(
        "Note B",
        id="b",
        links=[{"id": "a", "similarity": 0.85432}],
    )

    (cat_dir / "a.md").write_text(frontmatter.dumps(post_a), encoding="utf-8")
    (cat_dir / "b.md").write_text(frontmatter.dumps(post_b), encoding="utf-8")

    edges = build_edges(wiki_dir)
    assert len(edges) == 1
    edge = edges[0]
    assert set([edge["from"], edge["to"]]) == {"a", "b"}
    assert edge["similarity"] == 0.8543
    assert edge["type"] == "semantic"


def test_export_graph(tmp_path):
    output_file = tmp_path / "graph.json"
    nodes = [{"id": "n1", "label": "Node 1", "category": "Projects", "tags": [], "timestamp": "", "content_preview": ""}]
    edges = [{"from": "n1", "to": "n2", "similarity": 0.9, "type": "semantic"}]

    export_graph(nodes, edges, output=output_file)

    assert output_file.exists()
    data = json.loads(output_file.read_text(encoding="utf-8"))
    assert len(data["nodes"]) == 1
    assert len(data["edges"]) == 1
    assert data["metadata"]["total_nodes"] == 1
    assert data["metadata"]["total_edges"] == 1
    assert "generated_at" in data["metadata"]
