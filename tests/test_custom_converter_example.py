"""Tests for SDK client cleanup in ``examples/providers/custom_converter.py``."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from tenxgraph.core.state import AgentState, Message


REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_PATH = REPO_ROOT / "examples" / "providers" / "custom_converter.py"


def _load_example():
    spec = importlib.util.spec_from_file_location("custom_converter_example", EXAMPLE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _state(prompt: str = "Write a haiku about Python.") -> AgentState:
    return AgentState(context=[Message.text_message(prompt)])


def _fake_gemini_response(text: str = "Code flows like water") -> SimpleNamespace:
    part = SimpleNamespace(
        text=text,
        thought=False,
        function_call=None,
        inline_data=None,
        file_data=None,
    )
    usage = SimpleNamespace(
        candidates_token_count=5,
        prompt_token_count=4,
        total_token_count=9,
        cached_content_token_count=0,
        thoughts_token_count=0,
    )
    return SimpleNamespace(
        candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]), finish_reason="STOP")],
        usage_metadata=usage,
        model_version="gemini-2.5-flash",
        response_id="resp-gemini",
    )


def _fake_openai_response(text: str = "Silent types align") -> SimpleNamespace:
    message = SimpleNamespace(
        role="assistant",
        content=text,
        audio=None,
        images=None,
        reasoning_content=None,
        tool_calls=None,
    )
    usage = SimpleNamespace(
        prompt_tokens=4,
        completion_tokens=5,
        total_tokens=9,
        completion_tokens_details=None,
        prompt_tokens_details=None,
    )
    return SimpleNamespace(
        id="resp-openai",
        model="gpt-5-mini",
        created=1234567890,
        choices=[SimpleNamespace(message=message, finish_reason="stop")],
        usage=usage,
    )


class _FakeGeminiAsyncClient:
    """Matches ``google.genai.client.AsyncClient`` async context manager semantics."""

    def __init__(self, *, response=None, error: BaseException | None = None) -> None:
        self.entered = False
        self.exited = False
        self.aclosed = False
        self.calls: list[dict] = []
        self._response = response
        self._error = error

        async def _generate_content(**kwargs):
            self.calls.append(kwargs)
            if self._error is not None:
                raise self._error
            return self._response

        self.models = SimpleNamespace(generate_content=_generate_content)

    async def __aenter__(self) -> _FakeGeminiAsyncClient:
        self.entered = True
        return self

    async def __aexit__(self, *args) -> None:
        self.exited = True
        await self.aclose()

    async def aclose(self) -> None:
        self.aclosed = True


class _FakeGeminiClient:
    def __init__(self, aio: _FakeGeminiAsyncClient) -> None:
        self.aio = aio


class _FakeOpenAIClient:
    """Matches ``openai.AsyncOpenAI`` async context manager semantics."""

    def __init__(self, *, response=None, error: BaseException | None = None) -> None:
        self.entered = False
        self.exited = False
        self.closed = False
        self.calls: list[dict] = []
        self._response = response
        self._error = error

        async def _create(**kwargs):
            self.calls.append(kwargs)
            if self._error is not None:
                raise self._error
            return self._response

        self.chat = SimpleNamespace(completions=SimpleNamespace(create=_create))

    async def __aenter__(self) -> _FakeOpenAIClient:
        self.entered = True
        return self

    async def __aexit__(self, *args) -> None:
        self.exited = True
        await self.close()

    async def close(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_gemini_node_closes_async_client_on_success():
    mod = _load_example()
    aio = _FakeGeminiAsyncClient(response=_fake_gemini_response())

    with patch("google.genai.Client", return_value=_FakeGeminiClient(aio)):
        msg = await mod.gemini_node(_state("hi"), {})

    assert msg.text() == "Code flows like water"
    assert aio.entered and aio.exited and aio.aclosed
    assert aio.calls == [{"model": "gemini-2.5-flash", "contents": "hi"}]


@pytest.mark.asyncio
async def test_openai_node_closes_async_client_on_success():
    mod = _load_example()
    client = _FakeOpenAIClient(response=_fake_openai_response())

    with patch("openai.AsyncOpenAI", return_value=client):
        msg = await mod.openai_node(_state("hi"), {})

    assert msg.text() == "Silent types align"
    assert client.entered and client.exited and client.closed
    assert client.calls == [
        {"model": "gpt-5-mini", "messages": [{"role": "user", "content": "hi"}]}
    ]


@pytest.mark.asyncio
async def test_gemini_node_closes_async_client_on_request_and_conversion_errors():
    mod = _load_example()

    req_aio = _FakeGeminiAsyncClient(error=RuntimeError("gemini request failed"))
    with patch("google.genai.Client", return_value=_FakeGeminiClient(req_aio)):
        with pytest.raises(RuntimeError, match="gemini request failed"):
            await mod.gemini_node(_state(), {})
    assert req_aio.entered and req_aio.exited and req_aio.aclosed

    conv_aio = _FakeGeminiAsyncClient(response=_fake_gemini_response())
    with (
        patch("google.genai.Client", return_value=_FakeGeminiClient(conv_aio)),
        patch.object(
            mod.GoogleGenAIConverter,
            "convert_response",
            side_effect=ValueError("bad gemini payload"),
        ),
    ):
        with pytest.raises(ValueError, match="bad gemini payload"):
            await mod.gemini_node(_state(), {})
    assert conv_aio.entered and conv_aio.exited and conv_aio.aclosed


@pytest.mark.asyncio
async def test_openai_node_closes_async_client_on_request_and_conversion_errors():
    mod = _load_example()

    req_client = _FakeOpenAIClient(error=RuntimeError("openai request failed"))
    with patch("openai.AsyncOpenAI", return_value=req_client):
        with pytest.raises(RuntimeError, match="openai request failed"):
            await mod.openai_node(_state(), {})
    assert req_client.entered and req_client.exited and req_client.closed

    conv_client = _FakeOpenAIClient(response=_fake_openai_response())
    with (
        patch("openai.AsyncOpenAI", return_value=conv_client),
        patch.object(
            mod.OpenAIConverter,
            "convert_response",
            side_effect=ValueError("bad openai payload"),
        ),
    ):
        with pytest.raises(ValueError, match="bad openai payload"):
            await mod.openai_node(_state(), {})
    assert conv_client.entered and conv_client.exited and conv_client.closed


@pytest.mark.asyncio
async def test_main_preserves_provider_options_and_output(monkeypatch, capsys):
    mod = _load_example()
    assert set(mod.NODES) == {"gemini", "openai"}

    client = _FakeOpenAIClient(response=_fake_openai_response("Clean async exit"))
    monkeypatch.setattr(mod.sys, "argv", ["custom_converter.py", "openai"])
    with patch("openai.AsyncOpenAI", return_value=client):
        await mod.main()

    out = capsys.readouterr().out
    assert "assistant: Clean async exit" in out
    assert "usage:" in out
    assert client.entered and client.exited and client.closed
