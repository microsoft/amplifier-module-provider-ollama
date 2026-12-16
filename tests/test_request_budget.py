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


@pytest.mark.asyncio
async def test_ollama_request_budget_caps_output_consistently_with_build_options_and_summary_fit() -> None:
    """Small num_ctx windows (4096/8192) must satisfy portable summary fit AND match _build_options."""
    provider_4k = OllamaProvider(
        host="http://127.0.0.1:11434",
        config={"default_model": "qwen3:32b", "num_ctx": 4096, "max_tokens": 4096},
    )
    req = ChatRequest(
        messages=[Message(role="user", content="hello")],
        model="ignored-request-model",
    )
    d_4k = provider_4k.request_budget(req, context_estimate=50)
    assert not inspect.isawaitable(d_4k)
    opts_4k = await provider_4k._build_options("qwen3:32b", req, {})
    assert d_4k["max_output_tokens"] == 1024 == opts_4k["num_predict"]
    assert d_4k["input_limit_tokens"] == 3072
    # Portable summary request_fits invariant: measured + max_output_tokens <= input_limit_tokens
    assert d_4k["estimated_input_tokens"] + d_4k["max_output_tokens"] <= d_4k["input_limit_tokens"]

    provider_8k = OllamaProvider(
        host="http://127.0.0.1:11434",
        config={"default_model": "qwen3:32b", "num_ctx": 8192, "max_tokens": 4096},
    )
    req_8k_summary = ChatRequest(
        messages=[Message(role="user", content="summarize")],
        max_output_tokens=8192,
    )
    d_8k = provider_8k.request_budget(req_8k_summary, context_estimate=50)
    assert not inspect.isawaitable(d_8k)
    opts_8k = await provider_8k._build_options("qwen3:32b", req_8k_summary, {})
    assert d_8k["max_output_tokens"] == 2048 == opts_8k["num_predict"]
    assert d_8k["input_limit_tokens"] == 6144
    assert d_8k["estimated_input_tokens"] + d_8k["max_output_tokens"] <= d_8k["input_limit_tokens"]
