"""The custom provider example releases its locally owned SDK clients."""

from pathlib import Path
import runpy
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from tenxgraph.core.state import Message


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["openai", "gemini"])
@pytest.mark.parametrize("failure_at", [None, "request", "conversion"])
async def test_custom_converter_closes_client(monkeypatch, provider, failure_at):
    import dotenv
    from google import genai
    import openai

    monkeypatch.setattr(dotenv, "load_dotenv", lambda: False)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    example = runpy.run_path(
        str(Path(__file__).parents[1] / "examples/providers/custom_converter.py")
    )
    client = MagicMock()
    active = client.aio if provider == "gemini" else client
    active.__aenter__ = AsyncMock(return_value=active)
    active.__aexit__ = AsyncMock(return_value=False)
    raw_response, message = object(), Message.text_message("answer")
    request = AsyncMock(return_value=raw_response)
    conversion = AsyncMock(return_value=message)
    failure = RuntimeError("provider example failure")
    if failure_at == "request":
        request.side_effect = failure
    elif failure_at == "conversion":
        conversion.side_effect = failure
    factory = MagicMock(return_value=client)
    if provider == "gemini":
        monkeypatch.setattr(genai, "Client", factory)
        active.models.generate_content = request
        converter = example["GoogleGenAIConverter"]
        expected = {"model": "gemini-2.5-flash", "contents": "question"}
    else:
        monkeypatch.setattr(openai, "AsyncOpenAI", factory)
        active.chat.completions.create = request
        converter = example["OpenAIConverter"]
        expected = {
            "model": "gpt-5-mini",
            "messages": [{"role": "user", "content": "question"}],
        }
    monkeypatch.setattr(converter, "convert_response", conversion)
    state = SimpleNamespace(context=[Message.text_message("question")])
    if failure_at:
        with pytest.raises(RuntimeError) as caught:
            await example[f"{provider}_node"](state, {})
        assert caught.value is failure
    else:
        assert await example[f"{provider}_node"](state, {}) is message
    request.assert_awaited_once_with(**expected)
    if failure_at == "request":
        conversion.assert_not_awaited()
    else:
        conversion.assert_awaited_once_with(raw_response)
    active.__aenter__.assert_awaited_once()
    active.__aexit__.assert_awaited_once()
    args = active.__aexit__.await_args.args
    if failure_at:
        assert args[0] is RuntimeError and args[1] is failure and args[2] is not None
    else:
        assert args == (None, None, None)
