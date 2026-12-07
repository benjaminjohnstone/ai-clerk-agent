"""Tests for the embedding pipeline (Gemini API mocked)."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from retrieval import embeddings as emb


def _fake_client_returning(values: list[float]):
    fake_response = MagicMock()
    fake_response.embeddings = [MagicMock(values=values)]
    fake_models = MagicMock()
    fake_models.embed_content = MagicMock(return_value=fake_response)
    fake_client = MagicMock()
    fake_client.models = fake_models
    return fake_client, fake_models


def test_embed_text_returns_768_dim_vector():
    vector = [0.1] * 768
    fake_client, _ = _fake_client_returning(vector)
    with patch.object(emb, "_get_gemini_client", return_value=fake_client):
        out = emb.embed_text("council minutes from March")
    assert len(out) == 768
    assert all(isinstance(v, float) for v in out)


def test_embed_text_passes_input_to_gemini():
    vector = [0.0] * 768
    fake_client, fake_models = _fake_client_returning(vector)
    with patch.object(emb, "_get_gemini_client", return_value=fake_client):
        emb.embed_text("some section text")
    call = fake_models.embed_content.call_args
    assert "some section text" in call.kwargs["contents"]


def test_embed_text_truncates_long_input():
    vector = [0.0] * 768
    fake_client, fake_models = _fake_client_returning(vector)
    long_text = "x" * (emb.MAX_INPUT_CHARS + 1000)
    with patch.object(emb, "_get_gemini_client", return_value=fake_client):
        emb.embed_text(long_text)
    sent_text = fake_models.embed_content.call_args.kwargs["contents"]
    assert len(sent_text) == emb.MAX_INPUT_CHARS


def test_embed_text_raises_on_empty_input():
    with pytest.raises(ValueError, match="empty text"):
        emb.embed_text("")
    with pytest.raises(ValueError, match="empty text"):
        emb.embed_text("   \n  ")


def test_embed_text_raises_on_wrong_dimensions():
    fake_client, _ = _fake_client_returning([0.0] * 512)  # wrong size
    with patch.object(emb, "_get_gemini_client", return_value=fake_client):
        with pytest.raises(RuntimeError, match="768-dim"):
            emb.embed_text("text")


def test_embed_text_raises_on_no_embeddings():
    fake_response = MagicMock()
    fake_response.embeddings = []
    fake_models = MagicMock()
    fake_models.embed_content = MagicMock(return_value=fake_response)
    fake_client = MagicMock()
    fake_client.models = fake_models
    with patch.object(emb, "_get_gemini_client", return_value=fake_client):
        with pytest.raises(RuntimeError, match="no embeddings"):
            emb.embed_text("text")


def test_get_gemini_client_raises_when_no_key():
    from retrieval import gemini_client as gc
    with patch.object(gc, "GEMINI_API_KEY", ""):
        with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
            emb._get_gemini_client()


def test_embedding_dimensions_constant():
    assert emb.EMBEDDING_DIMENSIONS == 768
