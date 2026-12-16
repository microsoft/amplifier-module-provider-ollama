"""Tests for OllamaProvider.request_budget."""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from amplifier_core.message_models import ChatRequest, ImageBlock, Message, TextBlock

from amplifier_module_provider_ollama import OllamaProvider


def test_ollama_request_budget_synchronous_with_num_ctx_and_strips_images() -> None:
    provider = OllamaProvider(
        host="http://127.0.0.1:11434",
        config={"default_model": "qwen3:32b", "num_ctx": 65536, "max_tokens": 4096},
    )
    req = ChatRequest(
        messages=[
            Message(
                role="user",
                content=[
                    TextBlock(text="inspect screenshot"),
                    ImageBlock(
                        source={
                            "type": "base64",
                            "media_type": "image/png",
                            "data": "A" * 1_500_000,
                        }
                    ),
                ],
            )
        ]
    )
    decision = provider.request_budget(req, context_estimate=300)
    assert not inspect.isawaitable(decision)
    assert decision["context_window_tokens"] == 65536
    assert decision["input_limit_tokens"] == 65536 - 4096
    assert decision["estimated_input_tokens"] < 1000


@pytest.mark.asyncio
async def test_ollama_request_budget_lazily_queries_show_when_num_ctx_unset() -> None:
    provider = OllamaProvider(
        host="http://127.0.0.1:11434",
        config={"default_model": "llama3.3:70b"},
    )
    provider._client = SimpleNamespace(
        show=AsyncMock(return_value=SimpleNamespace(modelinfo={"llama.context_length": 131072}))
    )
    req = ChatRequest(messages=[Message(role="user", content="hello ollama")])
    pending = provider.request_budget(req, context_estimate=50)
    assert inspect.isawaitable(pending)
    decision = await pending
    assert decision["context_window_tokens"] == 131072
    assert decision["input_limit_tokens"] > 100_000

    # Cached on second call -> synchronous
    second = provider.request_budget(req, context_estimate=50)
    assert not inspect.isawaitable(second)
    assert second["context_window_tokens"] == 131072


def test_ollama_request_budget_matches_build_options_output_and_model_precedence() -> None:
    """request_budget must reserve full self.max_tokens (matching num_predict) and kwargs model."""
    provider = OllamaProvider(
        host="http://127.0.0.1:11434",
        config={"default_model": "qwen3:32b", "num_ctx": 8192, "max_tokens": 4096},
    )
    req = ChatRequest(
        messages=[Message(role="user", content="hello")],
        model="ignored-request-model",
    )
    decision = provider.request_budget(req, context_estimate=50)
    assert not inspect.isawaitable(decision)
    # Must reserve full 4096 (not capped to 8192 // 4 = 2048) to match _build_options().
    assert decision["max_output_tokens"] == 4096
    assert decision["input_limit_tokens"] == 8192 - 4096
