"""Completed streams retain media already emitted in delta messages."""

import pytest

from tenxgraph.runtime.adapters.llm.google_genai_converter import GoogleGenAIConverter
from tenxgraph.runtime.adapters.llm.openai_converter import OpenAIConverter


async def _stream(chunks):
    for chunk in chunks:
        yield chunk


def _assert_media_parity(messages, expected_types):
    final = messages[-1]
    assert final.delta is False
    media = [
        block
        for message in messages[:-1]
        for block in message.content
        if block.type in {"image", "audio", "video"}
    ]
    assert [block.type for block in media] == expected_types
    assert [block.type for block in final.content] == ["text", *expected_types]
    assert final.content[0].text == "hello world"
    assert [block.model_dump() for block in final.content[1:]] == [
        block.model_dump() for block in media
    ]
    assert all(message.message_id == final.message_id for message in messages)


@pytest.mark.asyncio
async def test_openai_chat_final_retains_streamed_media():
    chat = pytest.importorskip("openai.types.chat")

    def chunk(delta):
        return chat.ChatCompletionChunk.model_validate(
            {
                "id": "chatcmpl-test",
                "created": 0,
                "model": "gpt-4o",
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
            }
        )

    chunks = [
        chunk({"content": "hello ", "audio": {"data": "YWJj", "transcript": "hello"}}),
        chunk({"content": "world", "images": [{"url": "https://example.test/image.png"}]}),
    ]
    messages = [
        m async for m in OpenAIConverter().convert_streaming_response({}, "n", _stream(chunks))
    ]
    _assert_media_parity(messages, ["audio", "image"])


@pytest.mark.asyncio
async def test_google_final_retains_streamed_media():
    types = pytest.importorskip("google.genai.types")

    def chunk(parts):
        return types.GenerateContentResponse(
            candidates=[types.Candidate(content=types.Content(role="model", parts=parts))]
        )

    chunks = [
        chunk(
            [
                types.Part(text="hello "),
                types.Part(
                    file_data=types.FileData(
                        file_uri="https://example.test/i.png", mime_type="image/png"
                    )
                ),
            ]
        ),
        chunk(
            [
                types.Part(text="world"),
                types.Part(
                    file_data=types.FileData(
                        file_uri="https://example.test/a.wav", mime_type="audio/wav"
                    )
                ),
                types.Part(
                    file_data=types.FileData(
                        file_uri="https://example.test/v.mp4", mime_type="video/mp4"
                    )
                ),
            ]
        ),
    ]
    messages = [
        m async for m in GoogleGenAIConverter().convert_streaming_response({}, "n", _stream(chunks))
    ]
    _assert_media_parity(messages, ["image", "audio", "video"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("first_data", "second_data", "expected_data"),
    [("YWJj", "ZGVm", "YWJjZGVm"), ("YQ==", "Yg==", "YWI=")],
)
async def test_openai_final_joins_audio_deltas(first_data, second_data, expected_data):
    chat = pytest.importorskip("openai.types.chat")

    def chunk(audio=None, images=None):
        delta = {}
        if audio is not None:
            delta["audio"] = audio
        if images is not None:
            delta["images"] = images
        return chat.ChatCompletionChunk.model_validate(
            {
                "id": "chatcmpl-audio",
                "created": 0,
                "model": "gpt-4o",
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
            }
        )

    chunks = [
        chunk({"id": "audio-test", "transcript": "hello "}),
        chunk({"data": first_data}),
        chunk(images=[{"url": "https://example.test/image.png"}]),
        chunk({"data": second_data, "transcript": "world"}),
        chunk({"expires_at": 123456}),
    ]
    messages = [
        m async for m in OpenAIConverter().convert_streaming_response({}, "n", _stream(chunks))
    ]
    final = messages[-1]
    assert final.delta is False
    assert [block.type for block in final.content] == ["audio", "image"]
    audio = final.content[0]
    assert audio.media.data_base64 == expected_data
    assert audio.transcript == "hello world"
    assert [block.type for m in messages[:-1] for block in m.content] == [
        "audio", "image", "audio"
    ]


@pytest.mark.asyncio
async def test_openai_invalid_audio_does_not_discard_streamed_image(caplog):
    chat = pytest.importorskip("openai.types.chat")

    def chunk(delta):
        return chat.ChatCompletionChunk.model_validate(
            {
                "id": "chatcmpl-malformed-audio",
                "created": 0,
                "model": "gpt-4o",
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
            }
        )

    chunks = [
        chunk({"audio": {"data": "YQ=="}}),
        chunk({"images": [{"url": "https://example.test/image.png"}]}),
        chunk({"audio": {"data": "not-base64!"}}),
    ]
    messages = [
        m async for m in OpenAIConverter().convert_streaming_response({}, "n", _stream(chunks))
    ]
    final = messages[-1]
    assert final.delta is False
    assert [block.type for block in final.content] == ["image"]
    streamed_images = [
        block for message in messages[:-1] for block in message.content
        if block.type == "image"
    ]
    assert len(streamed_images) == 1
    assert final.content[0].model_dump() == streamed_images[0].model_dump()
    assert "Invalid base64 in streamed audio" in caplog.text


def test_audio_accumulator_accepts_mapping_fields_without_delta_block():
    from types import SimpleNamespace

    from tenxgraph.runtime.adapters.llm.openai_converter import _StreamMediaAccumulator

    accumulator = _StreamMediaAccumulator()
    accumulator.add_audio_delta(SimpleNamespace(audio={"transcript": "hello "}))
    accumulator.add_audio_delta(SimpleNamespace(audio={"data": "YQ==", "transcript": "world"}))
    accumulator.add_audio_delta(SimpleNamespace(audio={"data": "Yg=="}))

    blocks = accumulator.finish(OpenAIConverter())
    assert len(blocks) == 1
    assert blocks[0].type == "audio"
    assert blocks[0].media.data_base64 == "YWI="
    assert blocks[0].transcript == "hello world"


def test_audio_accumulator_retains_images_when_audio_conversion_fails(monkeypatch):
    from types import SimpleNamespace

    from tenxgraph.core.state import Message
    from tenxgraph.runtime.adapters.llm.openai_converter import _StreamMediaAccumulator

    converter = OpenAIConverter()
    images = converter._extract_image_blocks([{"url": "https://example.test/image.png"}])
    assert len(images) == 1
    accumulator = _StreamMediaAccumulator()
    accumulator.add_message(Message(role="assistant", content=images))
    accumulator.add_audio_delta(SimpleNamespace(audio={"data": "YQ=="}))
    monkeypatch.setattr(converter, "_extract_audio_block", lambda audio: None)

    blocks = accumulator.finish(converter)
    assert blocks == images
