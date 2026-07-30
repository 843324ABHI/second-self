# tests/test_classify.py
"""
Unit tests for classify.py module.
"""

from pathlib import Path
from unittest.mock import patch

import frontmatter
import pytest

from classify import _fallback_classification, _parse_llm_response, classify


def test_parse_valid_json():
    raw = '{"category": "Resources", "tags": ["ai"], "summary": "An AI note"}'
    r = _parse_llm_response(raw)
    assert r["category"] == "Resources"
    assert "ai" in r["tags"]
    assert r["summary"] == "An AI note"


def test_parse_invalid_category():
    raw = '{"category": "Bogus", "tags": [], "summary": "test"}'
    assert _parse_llm_response(raw)["category"] == "Archives"


def test_parse_malformed_json():
    assert _parse_llm_response("not json")["category"] == "Archives"


def test_fallback():
    r = _fallback_classification("some content")
    assert r["category"] == "Archives"
    assert isinstance(r["tags"], list)


def test_classify_writes_wiki(tmp_path, monkeypatch):
    raw_dir = tmp_path / "raw"
    wiki_dir = tmp_path / "wiki"
    raw_dir.mkdir()
    wiki_dir.mkdir()

    post = frontmatter.Post(
        "content",
        id="tid",
        timestamp="2026-01-01T00:00:00Z",
        type="note",
        source="cli",
    )
    raw_file = raw_dir / "tid.md"
    raw_file.write_text(frontmatter.dumps(post), encoding="utf-8")

    monkeypatch.setattr("classify.RAW_DIR", raw_dir)
    monkeypatch.setattr("classify.WIKI_DIR", wiki_dir)

    mock_meta = {"category": "Resources", "tags": ["test"], "summary": "A test"}
    with patch("classify._call_llm", return_value=mock_meta):
        result = classify(raw_file)

    assert result.exists()
    wp = frontmatter.load(str(result))
    assert wp["category"] == "Resources"
    assert wp["links"] == []
    assert wp["tags"] == ["test"]
    assert wp["summary"] == "A test"
