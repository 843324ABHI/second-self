# tests/test_capture.py
"""
Unit tests for capture.py module.
"""

import re
import uuid
from pathlib import Path

import frontmatter
import pytest

from capture import _detect_type, capture


def test_detect_url():
    assert _detect_type("https://example.com") == "url"


def test_detect_note():
    assert _detect_type("Just a plain text note") == "note"


def test_detect_file(tmp_path):
    f = tmp_path / "test.txt"
    f.write_text("hello")
    assert _detect_type(str(f)) == "file"


def test_capture_creates_file(tmp_path, monkeypatch):
    monkeypatch.setattr("capture.RAW_DIR", tmp_path)
    assert capture("test note").exists()


def test_capture_valid_uuid(tmp_path, monkeypatch):
    monkeypatch.setattr("capture.RAW_DIR", tmp_path)
    post = frontmatter.load(str(capture("uuid test")))
    uuid.UUID(post["id"])  # raises ValueError if invalid


def test_capture_has_timestamp(tmp_path, monkeypatch):
    monkeypatch.setattr("capture.RAW_DIR", tmp_path)
    post = frontmatter.load(str(capture("ts test")))
    assert re.match(r"\d{4}-\d{2}-\d{2}T", post["timestamp"])


def test_capture_url_type(tmp_path, monkeypatch):
    monkeypatch.setattr("capture.RAW_DIR", tmp_path)
    post = frontmatter.load(str(capture("https://example.com")))
    assert post["type"] == "url"


def test_capture_note_type(tmp_path, monkeypatch):
    monkeypatch.setattr("capture.RAW_DIR", tmp_path)
    assert frontmatter.load(str(capture("plain text")))["type"] == "note"


def test_capture_body_content(tmp_path, monkeypatch):
    monkeypatch.setattr("capture.RAW_DIR", tmp_path)
    assert "unique12345" in capture("unique12345").read_text(encoding="utf-8")
