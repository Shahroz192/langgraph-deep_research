#!/usr/bin/env python3
"""Tests for the OpenAI-compatible /v1/models endpoint."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fastapi.testclient import TestClient

from langgraph_deep_research.api import app


def test_list_models_returns_configured_backends():
    client = TestClient(app)
    response = client.get("/v1/models")

    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "list"
    # Both backends are configured via test env; each entry is a valid
    # OpenAI model object shape.
    for model in body["data"]:
        assert set(model) == {"id", "object", "owned_by"}
        assert model["object"] == "model"
