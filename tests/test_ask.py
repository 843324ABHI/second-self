# tests/test_ask.py
"""
Unit tests for ask.py module.
"""

from unittest.mock import MagicMock, patch
import numpy as np
import pytest

from ask import (
    _build_context,
    _cosine,
    _parse_llm_rag_response,
    _retrieve_notes,
)


def test_cosine_identical():
    v = np.array([1.0, 0.0])
    assert _cosine(v, v) == pytest.approx(1.0)


def test_cosine_orthogonal():
    assert _cosine(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == pytest.approx(0.0)


def test_build_context_respects_budget():
    notes = [
        {
            "id": f"n{i}",
            "summary": "Summary text",
            "content": "Content string " * 40,
            "category": "Resources",
            "tags": ["test"],
        }
        for i in range(20)
    ]
    ctx = _build_context(notes, max_tokens=100)  # max_chars = 400
    assert len(ctx) <= 600


def test_retrieve_notes_returns_top_k():
    q = np.array([1.0, 0.0], dtype=np.float32)
    index = {
        f"n{i}": {
            "vector": np.array([1.0 - i * 0.1, 0.0], dtype=np.float32),
            "title": f"Note {i}",
        }
        for i in range(10)
    }

    with patch("ask._find_note_path") as mp, patch("ask.frontmatter.load") as ml:
        mp.return_value = MagicMock()
        fmp = MagicMock()
        fmp.get.return_value = "Archives"
        fmp.content = "Sample content"
        ml.return_value = fmp

        results = _retrieve_notes(q, index, top_k=3)

    assert len(results) == 3
    assert results[0]["id"] == "n0"
    assert results[1]["id"] == "n1"
    assert results[2]["id"] == "n2"


def test_parse_llm_rag_response_valid():
    raw_json = '{"answer": "Test answer", "sources": ["n1", "n2"], "confidence": "high"}'
    parsed = _parse_llm_rag_response(raw_json)
    assert parsed["answer"] == "Test answer"
    assert parsed["sources"] == ["n1", "n2"]
    assert parsed["confidence"] == "high"


def test_parse_llm_rag_response_fallback():
    raw_text = "Some text before {\"answer\": \"Fallback answer\", \"sources\": [\"n1\"], \"confidence\": \"medium\"} text after"
    parsed = _parse_llm_rag_response(raw_text)
    assert parsed["answer"] == "Fallback answer"
    assert parsed["sources"] == ["n1"]
    assert parsed["confidence"] == "medium"
