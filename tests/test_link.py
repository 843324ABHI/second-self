# tests/test_link.py
"""
Unit tests for link.py module.
"""

import numpy as np
import pytest

from link import _cosine, find_related


def test_cosine_identical():
    v = np.array([1.0, 0.0])
    assert _cosine(v, v) == pytest.approx(1.0)


def test_cosine_orthogonal():
    assert _cosine(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == pytest.approx(0.0)


def test_cosine_zero_vector():
    assert _cosine(np.array([0.0, 0.0]), np.array([1.0, 0.0])) == 0.0


def test_find_related_threshold():
    index = {
        "a": {"vector": np.array([1.0, 0.0]), "title": "A"},
        "b": {"vector": np.array([0.99, 0.1]), "title": "B"},
        "c": {"vector": np.array([0.0, 1.0]), "title": "C"},
    }
    related = find_related("a", index, threshold=0.70)
    ids = [r["id"] for r in related]
    assert "b" in ids
    assert "c" not in ids


def test_find_related_excludes_self():
    index = {"a": {"vector": np.array([1.0, 0.0]), "title": "A"}}
    assert all(r["id"] != "a" for r in find_related("a", index, threshold=0.0))
