from __future__ import annotations

import base64
import importlib.util
import inspect
import logging
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any

from tenxgraph.core.llm.stream_idle import iter_with_idle_timeout
from tenxgraph.core.state.message import (
    Message,
    TokenUsages,
    generate_id,
)
from tenxgraph.core.state.message_block import (
    AudioBlock,
    ImageBlock,
    MediaRef,
    ReasoningBlock,
    TextBlock,
    ToolCallBlock,
)
from tenxgraph.utils.log_safety import log_safe

from .base_converter import BaseConverter, mark_stop_issue
from .openai_responses_converter import OpenAIResponsesConverter, is_responses_api_response
from .reasoning_utils import order_blocks, parse_think_tags, parse_thought_tags
from .tool_arguments import parse_tool_arguments


if TYPE_CHECKING:
    from openai.types.chat import ChatCompletion, ChatCompletionChunk


logger = logging.getLogger("tenxgraph.adapters.openai")


# The SDK is imported where it is used: importing it here costs about 0.2 s at startup.
HAS_OPENAI = importlib.util.find_spec("openai") is not None


@dataclass
class _PendingToolCall:
    """One indexed Chat Completions call, private to a single response stream."""

    raw: dict[str, Any] = field(default_factory=dict)
    fragments: list[Any] = field(default_factory=list)

    def add(self, delta: Any) -> None:
        # Only the first delta normally carries the ID, type and function name.
        if not self.raw and hasattr(delta, "model_dump"):
            self.raw = delta.model_dump()
        if getattr(delta, "id", None):
            self.raw["id"] = delta.id
        if getattr(delta, "type", None):
            self.raw["type"] = delta.type
        function = getattr(delta, "function", None)
        if getattr(function, "name", None):
            self.raw["function"] = {**(self.raw.get("function") or {}), "name": function.name}
        arguments = getattr(function, "arguments", None)
        if arguments is not None and arguments != "":
            self.fragments.append(arguments)

    def finish(self) -> dict[str, Any] | None:
        function = self.raw.get("function")
        if not self.raw.get("id") or not function or not function.get("name"):
            return None
        # The result is replayed as an assistant message on the next request.
        self.raw.pop("index", None)
        self.raw["type"] = self.raw.get("type") or "function"
        if all(isinstance(part, str) for part in self.fragments):
            function["arguments"] = "".join(self.fragments)
        else:
            # Accept an already-decoded object. Mixed fragments must fail validation.
            function["arguments"] = (
                self.fragments[0] if len(self.fragments) == 1 else self.fragments
            )
        return self.raw


class _StreamMediaAccumulator:
    """Collect image blocks and independently streamed audio fields."""

    def __init__(self) -> None:
        self.blocks: list[AudioBlock | ImageBlock] = []
        self.audio_data: list[str] = []
        self.audio_transcript: list[str] = []
        self.audio_position: int | None = None

    def add_audio_delta(self, delta: Any) -> None:
        audio = getattr(delta, "audio", None)
        if isinstance(audio, dict):
            data = audio.get("data")
            transcript = audio.get("transcript")
        else:
            data = getattr(audio, "data", None)
            transcript = getattr(audio, "transcript", None)
        if isinstance(data, str) and data:
            self.audio_data.append(data)
        if isinstance(transcript, str) and transcript:
            self.audio_transcript.append(transcript)

    def add_message(self, message: Message) -> None:
        for block in message.content:
            if isinstance(block, AudioBlock) and self.audio_position is None:
                self.audio_position = len(self.blocks)
            elif isinstance(block, ImageBlock):
                self.blocks.append(block)

    def finish(self, converter: OpenAIConverter) -> list[AudioBlock | ImageBlock]:
        if self.audio_data:
            try:
                data = base64.b64encode(
                    b"".join(base64.b64decode(chunk, validate=True) for chunk in self.audio_data)
                ).decode("ascii")
            except ValueError:
                logger.warning("Invalid base64 in streamed audio; omitting final audio block")
                return self.blocks
            audio = converter._extract_audio_block(
                {
                    "data": data,
                    "transcript": "".join(self.audio_transcript) or None,
                }
            )
            if audio is not None:
                position = (
                    self.audio_position if self.audio_position is not None else len(self.blocks)
                )
                self.blocks.insert(position, audio)
        return self.blocks


class OpenAIConverter(BaseConverter):
    """
    Converter for OpenAI responses to agentflow Message format.

    Handles both standard and streaming responses, extracting content, reasoning,
    tool calls, audio, images, and token usage details.

    Supports:
    - ChatCompletion responses
    - Streaming ChatCompletionChunk responses
    - Audio content (transcript + data)
    - Image content (URLs)
    - Reasoning content
    - Tool/function calls
    """

    async def convert_response(self, response: ChatCompletion) -> Message:  # type: ignore
        """
        Convert an OpenAI ChatCompletion to a Message.

        Args:
            response (ChatCompletion): The OpenAI ChatCompletion response object.

        Returns:
            Message: The converted message object.

        Raises:
            ImportError: If openai is not installed.
        """
        if not HAS_OPENAI:
            raise ImportError("openai is not installed. Please install it to use this converter.")

        # Auto-detect Responses API objects and delegate
        if is_responses_api_response(response):
            delegate = OpenAIResponsesConverter(state=self.state)
            return await delegate.convert_response(response)

        usages = self._extract_usage(response)

        choice = response.choices[0] if response.choices else None
        if not choice:
            logger.warning(
                "OpenAI response has no choices (id=%s, model=%s)",
                getattr(response, "id", None),
                getattr(response, "model", None),
            )
            logger.debug("OpenAI response: %s", log_safe(response, 2000))
            return self._build_empty_response_message(response, usages)

        message = choice.message
        parsed = getattr(message, "parsed", None)
        content, reasoning_content = self._extract_message_text_and_reasoning(message)
        blocks = self._build_response_blocks(message, content, reasoning_content)
        final_tool_calls = self._append_tool_call_blocks(message, blocks)

        logger.debug("Creating message from OpenAI response with id: %s", response.id)

        metadata = {
            "provider": "openai",
            "model": response.model,
            "finish_reason": choice.finish_reason or "UNKNOWN",
            "response_id": str(response.id or ""),
            "system_fingerprint": getattr(response, "system_fingerprint", None),
            "service_tier": getattr(response, "service_tier", None),
        }
        mark_stop_issue(metadata, choice.finish_reason, "OpenAI")

        return Message(
            message_id=generate_id(),
            role=message.role,
            content=order_blocks(blocks),
            parsed_content=parsed,
            timestamp=datetime.now().timestamp(),
            metadata=metadata,
            usages=usages,
            raw=response.model_dump(mode="json") if hasattr(response, "model_dump") else {},
            tools_calls=final_tool_calls if final_tool_calls else None,
        )

    @staticmethod
    def _extract_usage(response: ChatCompletion) -> TokenUsages:  # type: ignore
        """Extract token usage from a ChatCompletion response."""
        usage = response.usage
        return TokenUsages(
            completion_tokens=usage.completion_tokens if usage else 0,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            total_tokens=usage.total_tokens if usage else 0,
            reasoning_tokens=getattr(
                getattr(usage, "completion_tokens_details", None), "reasoning_tokens", 0
            )
            if usage
            else 0,
            cache_creation_input_tokens=0,
            cache_read_input_tokens=getattr(
                getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0
            )
            if usage
            else 0,
        )

    @staticmethod
    def _build_empty_response_message(
        response: ChatCompletion,  # type: ignore
        usages: TokenUsages,
    ) -> Message:
        """Build an empty assistant message when no choices were returned."""
        return Message(
            message_id=generate_id(),
            role="assistant",
            content=[],
            timestamp=datetime.now().timestamp(),
            metadata={
                "provider": "openai",
                "model": response.model,
                "finish_reason": "UNKNOWN",
                "response_id": str(response.id or ""),
            },
            usages=usages,
        )

    @staticmethod
    def _extract_message_text_and_reasoning(message: Any) -> tuple[str, str]:
        """Extract assistant text and reasoning, including inline reasoning tags."""
        content = message.content or ""
        reasoning_content = getattr(message, "reasoning_content", "") or ""
        if not reasoning_content:
            reasoning_content = getattr(message, "reasoning", "") or ""

        if not reasoning_content and content:
            content, think_reasoning = parse_think_tags(content)
            reasoning_content = think_reasoning or reasoning_content
        if not reasoning_content and content:
            content, thought_reasoning = parse_thought_tags(content)
            reasoning_content = thought_reasoning or reasoning_content

        return content, reasoning_content

    def _build_response_blocks(
        self,
        message: Any,
        content: str,
        reasoning_content: str,
    ) -> list:
        """Build non-tool content blocks for a response message."""
        blocks = []
        if reasoning_content:
            blocks.append(ReasoningBlock(summary=reasoning_content))
        if content:
            blocks.append(TextBlock(text=content))

        audio_block = self._extract_audio_block(getattr(message, "audio", None))
        if audio_block:
            blocks.append(audio_block)

        blocks.extend(self._extract_image_blocks(getattr(message, "images", None)))
        return blocks

    def _append_tool_call_blocks(self, message: Any, blocks: list) -> list[dict]:
        """Append tool call blocks and return raw tool call payloads."""
        final_tool_calls: list[dict] = []
        for tool_call in getattr(message, "tool_calls", None) or []:
            blocks.append(
                ToolCallBlock(
                    name=tool_call.function.name,
                    args=parse_tool_arguments(
                        tool_call.function.arguments, tool_name=tool_call.function.name
                    )[0],
                    id=tool_call.id,
                )
            )
            final_tool_calls.append(self._serialize_tool_call(tool_call))
        return final_tool_calls

    @staticmethod
    def _serialize_tool_call(tool_call: Any) -> dict:
        """Convert an OpenAI tool call object into a plain dictionary."""
        if hasattr(tool_call, "model_dump"):
            return tool_call.model_dump()
        return {
            "id": tool_call.id,
            "type": tool_call.type,
            "function": {
                "name": tool_call.function.name,
                "arguments": tool_call.function.arguments,
            },
        }

    def _extract_audio_block(self, audio_data: Any) -> AudioBlock | None:
        """Extract audio block from OpenAI audio data.

        Args:
            audio_data: Audio data from OpenAI response.

        Returns:
            AudioBlock | None: Audio block or None if invalid.
        """
        try:
            # OpenAI audio format: {id, data, transcript, expires_at}
            if hasattr(audio_data, "data"):
                data_base64 = audio_data.data
            elif isinstance(audio_data, dict):
                data_base64 = audio_data.get("data")
            else:
                return None

            if not data_base64:
                return None

            transcript = None
            if hasattr(audio_data, "transcript"):
                transcript = audio_data.transcript  # type: ignore
            elif isinstance(audio_data, dict):
                transcript = audio_data.get("transcript")

            media = MediaRef(
                kind="data",
                data_base64=data_base64,
                mime_type="audio/wav",  # OpenAI default
            )

            return AudioBlock(
                media=media,
                transcript=transcript,
            )
        except Exception as e:
            logger.warning("Failed to extract audio block: %s", e)
            return None

    def _extract_image_blocks(self, images_data: Any) -> list[ImageBlock]:
        """Extract image blocks from OpenAI images data.

        Args:
            images_data: List of image data from OpenAI response.

        Returns:
            list[ImageBlock]: List of image blocks.
        """
        blocks = []
        try:
            if not images_data:
                return blocks

            # Handle different formats
            if not isinstance(images_data, list):
                images_data = [images_data]

            for img in images_data:
                url = None
                if hasattr(img, "url"):
                    url = img.url
                elif isinstance(img, dict):
                    url = img.get("url")
                elif isinstance(img, str):
                    url = img

                if url:
                    media = MediaRef(
                        kind="url",
                        url=url,
                    )
                    blocks.append(ImageBlock(media=media))
        except Exception as e:
            logger.warning("Failed to extract image blocks: %s", e)

        return blocks

    def _extract_delta_content_blocks(
        self,
        delta: Any,
    ) -> tuple[str, str, list]:
        """Extract content blocks from a streaming delta.

        Args:
            delta: Delta object from streaming response.

        Returns:
            tuple: (text_part, reasoning_part, content_blocks)
        """
        text_part = delta.content or "" if hasattr(delta, "content") else ""
        content_blocks = []

        reasoning_part = (
            getattr(delta, "reasoning_content", "") or ""
            if hasattr(delta, "reasoning_content")
            else ""
        )
        # OpenRouter streams reasoning via `delta.reasoning` (not `reasoning_content`)
        if not reasoning_part:
            reasoning_part = getattr(delta, "reasoning", "") or ""
        if reasoning_part:
            content_blocks.append(ReasoningBlock(summary=reasoning_part))
        if text_part:
            content_blocks.append(TextBlock(text=text_part))

        # Extract audio if present in delta
        audio_data = getattr(delta, "audio", None) if hasattr(delta, "audio") else None
        if audio_data:
            audio_block = self._extract_audio_block(audio_data)
            if audio_block:
                content_blocks.append(audio_block)

        # Extract images if present in delta
        images_data = getattr(delta, "images", None) if hasattr(delta, "images") else None
        if images_data:
            image_blocks = self._extract_image_blocks(images_data)
            content_blocks.extend(image_blocks)

        return text_part, reasoning_part, content_blocks

    def _process_delta_tool_calls(
        self,
        delta: Any,
        tool_calls: list,
        pending: dict[int, _PendingToolCall],
        content_blocks: list,
    ) -> None:
        """Process tool calls from delta.

        Args:
            delta: Delta object from streaming response.
            tool_calls: List to append tool calls to.
            pending: Indexed calls awaiting the rest of their arguments.
            content_blocks: List to append tool call blocks to.
        """
        if not hasattr(delta, "tool_calls") or not delta.tool_calls:
            return

        for tc in delta.tool_calls:
            index = getattr(tc, "index", None)
            if isinstance(index, int):
                if index not in pending:
                    pending[index] = _PendingToolCall()
                pending[index].add(tc)
                continue

            # Some compatible providers send whole, unindexed calls.
            if not getattr(tc, "id", None) or any(call["id"] == tc.id for call in tool_calls):
                continue

            # Extract function details
            func_name = tc.function.name if hasattr(tc, "function") and tc.function else ""
            func_args = (
                tc.function.arguments
                if hasattr(tc, "function") and tc.function and hasattr(tc.function, "arguments")
                else "{}"
            )

            if func_name and func_args:
                # Invalid arguments keep their raw string in ``tool_calls`` so the
                # ToolNode answers with a tool error instead of running the tool.
                args_dict, _ = parse_tool_arguments(func_args, tool_name=func_name)
                content_blocks.append(
                    ToolCallBlock(
                        name=func_name,
                        args=args_dict,
                        id=tc.id,
                    )
                )

                # Store raw tool call
                if hasattr(tc, "model_dump"):
                    tool_calls.append(tc.model_dump())
                else:
                    tool_calls.append(
                        {
                            "id": tc.id,
                            "type": getattr(tc, "type", "function"),
                            "function": {
                                "name": func_name,
                                "arguments": func_args,
                            },
                        }
                    )

    def _process_chunk(
        self,
        chunk: ChatCompletionChunk | None,  # type: ignore
        accumulated_content: str,
        accumulated_reasoning_content: str,
        tool_calls: list,
        pending: dict[int, _PendingToolCall],
        message_id: str | int,
    ) -> tuple[str, str, Message | None]:
        """
        Process a single chunk from an OpenAI streaming response.

        Args:
            chunk: The current chunk from the stream.
            accumulated_content: Accumulated text content so far.
            accumulated_reasoning_content: Accumulated reasoning content so far.
            tool_calls: List of tool calls detected so far.
            pending: Indexed calls awaiting the rest of their arguments.
            message_id: The id shared by every message of this response.

        Returns:
            tuple: Updated accumulated content, reasoning, and Message (if any).
        """
        if not chunk:
            return accumulated_content, accumulated_reasoning_content, None

        if not chunk.choices or len(chunk.choices) == 0:
            return accumulated_content, accumulated_reasoning_content, None

        delta = chunk.choices[0].delta
        if delta is None:
            return accumulated_content, accumulated_reasoning_content, None

        # Extract content blocks
        text_part, reasoning_part, content_blocks = self._extract_delta_content_blocks(delta)
        accumulated_content += text_part
        accumulated_reasoning_content += reasoning_part

        # Handle tool calls if present
        self._process_delta_tool_calls(delta, tool_calls, pending, content_blocks)

        output_message = Message(
            message_id=message_id,
            role="assistant",
            content=order_blocks(content_blocks),
            tools_calls=tool_calls,
            delta=True,
        )

        return accumulated_content, accumulated_reasoning_content, output_message

    async def _iterate_stream_chunks(self, stream: Any) -> AsyncGenerator[Any]:
        """Yield chunks from either async or sync OpenAI streams.

        Errors raised by the stream (dropped connection, rate limit) propagate:
        swallowing them would save a truncated answer as a complete one.
        """
        if hasattr(stream, "__aiter__"):
            async for chunk in iter_with_idle_timeout(stream):
                yield chunk
        else:
            for chunk in stream:
                yield chunk

    @staticmethod
    def _stream_usage(usage: Any) -> TokenUsages | None:
        """Build TokenUsages from a chunk's ``usage`` (sent last with include_usage)."""
        if usage is None:
            return None
        prompt = getattr(usage, "prompt_tokens", None)
        completion = getattr(usage, "completion_tokens", None)
        if not isinstance(prompt, int) or not isinstance(completion, int):
            return None
        total = getattr(usage, "total_tokens", None)
        reasoning = getattr(
            getattr(usage, "completion_tokens_details", None), "reasoning_tokens", 0
        )
        cached = getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0)
        return TokenUsages(
            completion_tokens=completion,
            prompt_tokens=prompt,
            total_tokens=total if isinstance(total, int) else prompt + completion,
            reasoning_tokens=reasoning if isinstance(reasoning, int) else 0,
            cache_creation_input_tokens=0,
            cache_read_input_tokens=cached if isinstance(cached, int) else 0,
        )

    @staticmethod
    def _extract_stream_reasoning(
        accumulated_content: str,
        accumulated_reasoning_content: str,
    ) -> tuple[str, str]:
        """Recover reasoning from inline tags when no dedicated reasoning delta exists."""
        if not accumulated_reasoning_content and accumulated_content:
            accumulated_content, think_reasoning = parse_think_tags(accumulated_content)
            accumulated_reasoning_content = think_reasoning or accumulated_reasoning_content
        if not accumulated_reasoning_content and accumulated_content:
            accumulated_content, thought_reasoning = parse_thought_tags(accumulated_content)
            accumulated_reasoning_content = thought_reasoning or accumulated_reasoning_content
        return accumulated_content, accumulated_reasoning_content

    @staticmethod
    def _build_stream_blocks(
        accumulated_content: str,
        accumulated_reasoning_content: str,
        tool_calls: list[dict],
    ) -> list:
        """Build the final block list for a streaming response."""
        blocks = []
        if accumulated_reasoning_content:
            blocks.append(ReasoningBlock(summary=accumulated_reasoning_content))
        if accumulated_content:
            blocks.append(TextBlock(text=accumulated_content))
        for tc in tool_calls:
            func_data = tc.get("function", {})
            blocks.append(
                ToolCallBlock(
                    name=func_data.get("name", ""),
                    args=parse_tool_arguments(
                        func_data.get("arguments", "{}"), tool_name=func_data.get("name", "")
                    )[0],
                    id=tc.get("id", ""),
                )
            )
        return blocks

    async def _handle_stream(
        self,
        config: dict,
        node_name: str,
        stream: Any,
        meta: dict | None = None,
    ) -> AsyncGenerator[Message]:
        """
        Handle an OpenAI streaming response and yield Message objects for each chunk.

        Args:
            config (dict): Node configuration parameters.
            node_name (str): Name of the node processing the response.
            stream: The OpenAI streaming response object.
            meta (dict | None): Optional metadata for conversion.

        Yields:
            Message: Converted message chunk from the stream.
        """
        accumulated_content = ""
        media = _StreamMediaAccumulator()
        tool_calls = []
        pending: dict[int, _PendingToolCall] = {}
        accumulated_reasoning_content = ""
        finish_reason: str | None = None
        stream_usage: TokenUsages | None = None
        stream_model: str | None = None
        # One id for every delta message and the final message of this response.
        message_id = generate_id()

        is_awaitable = inspect.isawaitable(stream)

        # Await stream if necessary
        if is_awaitable:
            stream = await stream

        async for chunk in self._iterate_stream_chunks(stream):
            usage = self._stream_usage(getattr(chunk, "usage", None))
            if usage is not None:
                stream_usage = usage
            if isinstance(getattr(chunk, "model", None), str):
                stream_model = chunk.model
            choices = getattr(chunk, "choices", None)
            if isinstance(choices, list) and choices:
                reason = getattr(choices[0], "finish_reason", None)
                if isinstance(reason, str) and reason:
                    finish_reason = reason
                media.add_audio_delta(getattr(choices[0], "delta", None))
            accumulated_content, accumulated_reasoning_content, message = self._process_chunk(
                chunk,
                accumulated_content,
                accumulated_reasoning_content,
                tool_calls,
                pending,
                message_id,
            )
            if message:
                media.add_message(message)
                yield message

        # Wait for the end of the stream before parsing or exposing indexed arguments.
        seen = {tc["id"] for tc in tool_calls}
        for index in sorted(pending):
            call = pending[index].finish()
            if call and call["id"] not in seen:
                tool_calls.append(call)
                seen.add(call["id"])

        # After streaming, yield final message
        metadata = meta or {}
        metadata["provider"] = "openai"
        metadata["node_name"] = node_name
        metadata["thread_id"] = config.get("thread_id")
        if stream_model:
            metadata["model"] = stream_model
        if finish_reason:
            metadata["finish_reason"] = finish_reason
            mark_stop_issue(metadata, finish_reason, "OpenAI")

        accumulated_content, accumulated_reasoning_content = self._extract_stream_reasoning(
            accumulated_content,
            accumulated_reasoning_content,
        )
        blocks = self._build_stream_blocks(
            accumulated_content,
            accumulated_reasoning_content,
            tool_calls,
        )

        logger.debug(
            "Stream done - Content: %s, Reasoning: %s, Tool Calls: %s",
            accumulated_content,
            accumulated_reasoning_content,
            len(tool_calls),
        )

        message = Message(
            role="assistant",
            message_id=message_id,
            content=order_blocks([*blocks, *media.finish(self)]),
            delta=False,
            tools_calls=tool_calls,
            metadata=metadata,
            **({"usages": stream_usage} if stream_usage is not None else {}),
        )
        yield message

    async def convert_streaming_response(
        self,
        config: dict,
        node_name: str,
        response: Any,
        meta: dict | None = None,
    ) -> AsyncGenerator[Message]:
        """
        Convert an OpenAI streaming or standard response to Message(s).

        Args:
            config (dict): Node configuration parameters.
            node_name (str): Name of the node processing the response.
            response (Any): The OpenAI response object (stream or standard).
            meta (dict | None): Optional metadata for conversion.

        Yields:
            Message: Converted message(s) from the response.

        Raises:
            ImportError: If openai is not installed.
            Exception: If response type is unsupported.
        """
        if not HAS_OPENAI:
            raise ImportError("openai is not installed. Please install it to use this converter.")

        # Auto-detect Responses API objects and delegate
        if is_responses_api_response(response):
            delegate = OpenAIResponsesConverter(state=self.state)
            async for msg in delegate.convert_streaming_response(config, node_name, response, meta):
                yield msg
            return

        # A whole ChatCompletion (for example from chat.completions.parse) is a pydantic
        # model, which defines __iter__, so it must be tested before the stream check.
        from openai.types.chat import ChatCompletion

        if isinstance(response, ChatCompletion):
            yield await self.convert_response(response)
        # Check if it's a streaming response (async generator or iterator)
        elif hasattr(response, "__aiter__") or hasattr(response, "__iter__"):
            async for event in self._handle_stream(
                config or {},
                node_name or "",
                response,
                meta,
            ):
                yield event
        else:
            raise Exception("Unsupported response type for OpenAIConverter")
