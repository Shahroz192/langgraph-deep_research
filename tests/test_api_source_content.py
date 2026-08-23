#!/usr/bin/env python3
"""Tests for the /source-content reader endpoint."""

import os
import sys
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fastapi.testclient import TestClient

from langgraph_deep_research.api import app


client = TestClient(app)


def test_source_content_rejects_non_http_schemes():
    response = client.get("/source-content", params={"url": "ftp://example.com/x"})
    assert response.status_code == 400


def test_source_content_returns_scraped_text():
    with patch("langgraph_deep_research.api.scrape") as mock:
        mock.invoke.return_value = {"title": "T", "content": "Body text."}
        response = client.get(
            "/source-content", params={"url": "https://example.com/a"}
        )

    assert response.status_code == 200
    body = response.json()
    assert body == {"title": "T", "content": "Body text."}
    mock.invoke.assert_called_once_with({"url": "https://example.com/a"})


def test_source_content_502_when_extraction_fails():
    with patch("langgraph_deep_research.api.scrape") as mock:
        mock.invoke.return_value = {"title": "", "content": ""}
        response = client.get(
            "/source-content", params={"url": "https://example.com/empty"}
        )

    assert response.status_code == 502


class _FakePreviewResponse:
    def __init__(self, text, content_type, url="https://example.com/a"):
        self.text = text
        self.headers = {"content-type": content_type}
        self.url = url

    def raise_for_status(self):
        pass


def test_preview_rejects_non_http_schemes():
    response = client.get("/preview", params={"url": "file:///etc/passwd"})
    assert response.status_code == 400


def test_preview_injects_base_tag_into_html():
    with patch("langgraph_deep_research.api.requests.get") as mock_get:
        mock_get.return_value = _FakePreviewResponse(
            "<html><head><title>t</title></head><body>hi</body></html>", "text/html"
        )
        response = client.get("/preview", params={"url": "https://example.com/a"})

    assert response.status_code == 200
    body = response.text
    assert '<base href="https://example.com/a">' in body
    assert body.index("<base") < body.index("<title>")


def test_preview_non_html_returns_notice_page():
    with patch("langgraph_deep_research.api.requests.get") as mock_get:
        mock_get.return_value = _FakePreviewResponse("%PDF-1.4", "application/pdf")
        response = client.get(
            "/preview", params={"url": "https://example.com/paper.pdf"}
        )

    assert response.status_code == 200
    assert "not an HTML page" in response.text
