"""
Converter for Google Generative AI SDK responses to agentflow Message format.

This module provides conversion utilities for Google's google-genai SDK,
supporting both standard and streaming responses.
"""

from __future__ import annotations

import base64
import importlib.util
import inspect
import json
import logging
from collections.abc import AsyncGenerator
from datetime import datetime
from typing import TYPE_CHECKING, Any, cast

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
    VideoBlock,
)
from tenxgraph.utils.log_safety import log_safe

from .base_converter import BaseConverter, mark_stop_issue
from .reasoning_utils import order_blocks
from .tool_arguments import parse_tool_arguments


if TYPE_CHECKING:
    from google.genai.types import GenerateContentResponse


logger = logging.getLogger("tenxgraph.adapters.google_genai")


# The SDK is imported where it is used: importing it here costs about a second at startup.
try:
    HAS_GOOGLE_GENAI = importlib.util.find_spec("google.genai") is not None
except ImportError:  # no ``google`` package at all
    HAS_GOOGLE_GENAI = False


def _generate_content_response() -> type:
    from google.genai.types import GenerateContentResponse

    return GenerateContentResponse


def function_declaration(types: Any, function: dict[str, Any]) -> Any:
    """Build a Gemini ``FunctionDeclaration`` from an OpenAI-style ``function`` dict."""
    kwargs: dict[str, Any] = {
        "name": function["name"],
        "description": function.get("description", ""),
    }
    if function.get("parameters") is not None:
        kwargs["parameters_json_schema"] = function["parameters"]
    return types.FunctionDeclaration(**kwargs)


class GoogleGenAIConverter(BaseConverter):
    """
    Converter for Google Generative AI responses to agentflow Message format.

    Handles both standard and streaming responses, extracting content, reasoning,
    tool calls, and token usage details from Google's GenerateContentResponse.
    """

    async def convert_response(self, response: GenerateContentResponse) -> Message:
        """
        Convert a Google GenAI GenerateContentResponse to a Message.

        Args:
            response (GenerateContentResponse): The Google GenAI model response object.

        Returns:
            Message: The converted message object.

        Raises:
            ImportError: If google-genai is not installed.
        """
        # Note: Import check removed to allow for mocking in tests
        # The typing will ensure correct usage in production

        # Extract candidates (Google GenAI can return multiple candidates)
        candidates = response.candidates or []
        if not candidates:
            feedback = getattr(response, "prompt_feedback", None)
            logger.warning(
                "Google GenAI response has no candidates (block_reason=%s)",
                getattr(feedback, "block_reason", None),
            )
            logger.debug("Google GenAI response: %s", log_safe(response, 2000))
            # Return empty message if no candidates; blocked prompts still bill input tokens
            return self._create_empty_message(
                raw=self._dump_raw(response), usages=self._extract_usage_metadata(response)
            )

        # Take the first candidate
        candidate = candidates[0]
        content = candidate.content

        # Extract usage metadata
        usages = self._extract_usage_metadata(response)

        # Extract parts from content
        parts = (content.parts or []) if content else []
        if parts is None:
            logger.warning(
                "Google GenAI response content has no parts (finish_reason=%s)",
                getattr(candidate, "finish_reason", None),
            )
            logger.debug("Google GenAI response: %s", log_safe(response, 2000))

        blocks, tools_calls, _ = self._process_parts(parts)

        # Get model version and other metadata
        model_version = response.model_version or ""
        finish_reason = candidate.finish_reason if candidate else "UNKNOWN"

        parsed = getattr(response, "parsed", None)

        metadata = {
            "provider": "google_genai",
            "model": model_version,
            # The enum name ("STOP"), as the stream path writes it, not "FinishReason.STOP".
            "finish_reason": str(getattr(finish_reason, "name", finish_reason)),
            "response_id": str(getattr(response, "response_id", None) or ""),
        }
        mark_stop_issue(metadata, finish_reason, "Google GenAI")

        return Message(
            message_id=generate_id(),
            role="assistant",
            content=order_blocks(blocks),
            timestamp=datetime.now().timestamp(),
            metadata=metadata,
            usages=usages,
            raw=self._dump_raw(response),
            tools_calls=tools_calls if tools_calls else None,
            parsed_content=parsed,
        )

    def _dump_raw(self, response: Any) -> dict[str, Any] | None:
        """JSON-safe dump of the provider response, without the HTTP envelope."""
        if hasattr(response, "model_dump"):
            return response.model_dump(
                mode="json", exclude_none=True, exclude={"sdk_http_response"}
            )
        return None

    def _create_empty_message(
        self, raw: dict[str, Any] | None = None, usages: TokenUsages | None = None
    ) -> Message:
        """Create an empty assistant message."""
        return Message(
            message_id=generate_id(),
            role="assistant",
            content=[],
            timestamp=datetime.now().timestamp(),
            metadata={"provider": "google_genai", "model": ""},
            raw=raw,
            usages=usages,
        )

    def _extract_usage_metadata(self, response: Any) -> TokenUsages:
        """Extract token usage metadata from response."""
        usage_metadata = response.usage_metadata or {}
        return TokenUsages(
            completion_tokens=getattr(usage_metadata, "candidates_token_count", 0) or 0,
            prompt_tokens=getattr(usage_metadata, "prompt_token_count", 0) or 0,
            total_tokens=getattr(usage_metadata, "total_token_count", 0) or 0,
            cache_creation_input_tokens=0,
            cache_read_input_tokens=getattr(usage_metadata, "cached_content_token_count", 0) or 0,
            reasoning_tokens=getattr(usage_metadata, "thoughts_token_count", 0) or 0,
        )

    def _process_parts(self, parts: list) -> tuple[list, list, str]:
        """Process content parts and extract blocks, tool calls, and reasoning."""
        blocks = []
        tools_calls = []
        reasoning_content = ""

        for part in parts:
            reasoning = self._process_reasoning_part(part, blocks)
            if reasoning:
                reasoning_content = reasoning
                continue

            self._process_text_part(part, blocks)
            self._process_function_call_part(part, blocks, tools_calls)
            self._process_inline_media_part(part, blocks)
            self._process_file_media_part(part, blocks)

        return blocks, tools_calls, reasoning_content

    def _process_text_part(self, part: Any, blocks: list) -> None:
        """Process text part."""
        if part.text:
            blocks.append(TextBlock(text=part.text))

    def _process_reasoning_part(self, part: Any, blocks: list) -> str:
        """Process reasoning (thought) part."""
        if hasattr(part, "thought") and part.thought:
            # When part.thought is True, the actual content is in part.text
            thought_content = part.text if hasattr(part, "text") else ""
            if thought_content:
                blocks.append(ReasoningBlock(summary=thought_content))
            return thought_content
        return ""

    def _process_function_call_part(self, part: Any, blocks: list, tools_calls: list) -> None:
        """Process function call part."""
        if hasattr(part, "function_call") and part.function_call:
            func_call = part.function_call
            tool_call_id = generate_id()

            # Parse args - they should be a dict
            args = dict(func_call.args) if func_call.args else {}

            blocks.append(
                ToolCallBlock(
                    name=func_call.name,
                    args=args,
                    id=tool_call_id,
                )
            )

            tool_call_dict: dict[str, Any] = {
                "id": tool_call_id,
                "function": {"name": func_call.name, "arguments": json.dumps(args)},
                "type": "function",
            }
            # Preserve thought_signature bytes so they can be replayed verbatim
            # in subsequent requests. Gemini 3 strictly requires signatures on
            # function call parts; Gemini 2.5 also benefits from them.
            sig = getattr(part, "thought_signature", None)
            if sig:
                tool_call_dict["thought_signature"] = base64.b64encode(sig).decode()

            tools_calls.append(tool_call_dict)

    def _process_inline_media_part(self, part: Any, blocks: list) -> None:
        """Process inline media (images, audio, video) part."""
        if hasattr(part, "inline_data") and part.inline_data:
            inline_data = part.inline_data
            mime_type = inline_data.mime_type or ""

            data = inline_data.data
            if isinstance(data, bytes):
                # The SDK returns raw bytes; MediaRef.data_base64 holds a base64 string.
                data = base64.b64encode(data).decode()
            self._add_media_block_by_type(blocks, mime_type, data, kind="data")

    def _process_file_media_part(self, part: Any, blocks: list) -> None:
        """Process file media (images, audio, video) part."""
        if hasattr(part, "file_data") and part.file_data:
            file_data = part.file_data
            mime_type = file_data.mime_type or ""

            self._add_media_block_by_type(blocks, mime_type, file_data.file_uri, kind="url")

    def _add_media_block_by_type(
        self, blocks: list, mime_type: str, data: str | Any, kind: str
    ) -> None:
        """Add appropriate media block based on MIME type."""
        media = MediaRef(
            kind=kind,
            data_base64=data if kind == "data" else None,
            url=data if kind == "url" else None,
            mime_type=mime_type,
        )

        if mime_type.startswith("image/"):
            blocks.append(ImageBlock(media=media))
        elif mime_type.startswith("audio/"):
            blocks.append(AudioBlock(media=media))
        elif mime_type.startswith("video/"):
            blocks.append(VideoBlock(media=media))

    def _extract_delta_content_blocks(
        self,
        candidate: Any,
    ) -> tuple[str, str, list, list]:
        """Extract content blocks from a streaming candidate.

        Args:
            candidate: Candidate object from streaming response.

        Returns:
            tuple: (text_part, reasoning_part, content_blocks, tools_calls)
        """
        text_part = ""
        reasoning_part = ""
        content_blocks = []
        tools_calls = []

        if not candidate or not candidate.content:
            return text_part, reasoning_part, content_blocks, tools_calls

        content = candidate.content
        parts = (content.parts or []) if content else []

        for part in parts:
            # Handle thought parts (reasoning) first
            if hasattr(part, "thought") and part.thought:
                thought_content = part.text if hasattr(part, "text") else ""
                if thought_content:
                    reasoning_part += thought_content
                    content_blocks.append(ReasoningBlock(summary=thought_content))
                # Skip text processing for thought parts
                continue

            # Handle text parts
            if hasattr(part, "text") and part.text:
                text_part += part.text
                content_blocks.append(TextBlock(text=part.text))

            # Handle function calls
            if hasattr(part, "function_call") and part.function_call:
                func_call = part.function_call
                tool_call_id = generate_id()

                # Parse args - they should be a dict
                args = dict(func_call.args) if func_call.args else {}

                content_blocks.append(
                    ToolCallBlock(
                        name=func_call.name,
                        args=args,
                        id=tool_call_id,
                    )
                )

                tool_call_dict: dict[str, Any] = {
                    "id": tool_call_id,
                    "function": {"name": func_call.name, "arguments": json.dumps(args)},
                    "type": "function",
                }
                # Preserve thought_signature bytes so they can be replayed verbatim
                # in subsequent requests (streaming path).
                sig = getattr(part, "thought_signature", None)
                if sig:
                    tool_call_dict["thought_signature"] = base64.b64encode(sig).decode()

                tools_calls.append(tool_call_dict)

            # Handle inline media (images, audio, video) in streaming chunks
            if hasattr(part, "inline_data") and part.inline_data:
                self._process_inline_media_part(part, content_blocks)

            # Handle file media in streaming chunks
            if hasattr(part, "file_data") and part.file_data:
                self._process_file_media_part(part, content_blocks)

        return text_part, reasoning_part, content_blocks, tools_calls

    def _process_chunk(
        self,
        chunk: Any,
        seq: int,
        accumulated_content: str,
        accumulated_reasoning_content: str,
        tool_calls: list,
        tool_ids: set,
        message_id: str | int,
    ) -> tuple[str, str, list, int, Message | None]:
        """
        Process a single chunk from a Google GenAI streaming response.

        Args:
            chunk: The current chunk from the stream.
            seq (int): Sequence number of the chunk.
            accumulated_content (str): Accumulated text content so far.
            accumulated_reasoning_content (str): Accumulated reasoning content so far.
            tool_calls (list): List of tool calls detected so far.
            tool_ids (set): Set of tool call IDs to avoid duplicates.
            message_id: The id shared by every message of this response.

        Returns:
            tuple: Updated accumulated content, reasoning, tool calls, sequence,
                and Message (if any).
        """
        if not chunk:
            return accumulated_content, accumulated_reasoning_content, tool_calls, seq, None

        candidates = chunk.candidates or []
        if not candidates:
            return accumulated_content, accumulated_reasoning_content, tool_calls, seq, None

        candidate = candidates[0]

        # Extract content blocks
        text_part, reasoning_part, content_blocks, new_tools = self._extract_delta_content_blocks(
            candidate
        )
        accumulated_content += text_part
        accumulated_reasoning_content += reasoning_part

        # Handle tool calls
        for tool_call in new_tools:
            tool_id = tool_call.get("id")
            if tool_id and tool_id not in tool_ids:
                tool_ids.add(tool_id)
                tool_calls.append(tool_call)

        output_message = Message(
            message_id=message_id,
            role="assistant",
            content=order_blocks(content_blocks),
            tools_calls=tool_calls if tool_calls else None,
            delta=True,
        )

        return (
            accumulated_content,
            accumulated_reasoning_content,
            tool_calls,
            seq,
            output_message,
        )

    @staticmethod
    def _chunk_finish_reason(chunk: Any) -> Any:
        """Return the first candidate's finish reason on a stream chunk, if set."""
        candidates = getattr(chunk, "candidates", None)
        if not isinstance(candidates, list | tuple) or not candidates:
            return None
        return getattr(candidates[0], "finish_reason", None) or None

    def _chunk_usage(self, chunk: Any) -> TokenUsages | None:
        """Return token usage when a stream chunk carries ``usage_metadata``."""
        meta = getattr(chunk, "usage_metadata", None)
        if meta is None:
            return None
        try:
            return self._extract_usage_metadata(chunk)
        except Exception:
            logger.debug("Ignoring unreadable usage_metadata on stream chunk", exc_info=True)
            return None

    async def _handle_stream(
        self,
        config: dict,
        node_name: str,
        stream: Any,
        meta: dict | None = None,
    ) -> AsyncGenerator[Message]:
        """
        Handle a Google GenAI streaming response and yield Message objects for each chunk.

        Args:
            config (dict): Node configuration parameters.
            node_name (str): Name of the node processing the response.
            stream: The Google GenAI streaming response object.
            meta (dict | None): Optional metadata for conversion.

        Yields:
            Message: Converted message chunk from the stream.
        """
        accumulated_content = ""
        media_blocks: list[AudioBlock | ImageBlock | VideoBlock] = []
        tool_calls = []
        tool_ids = set()
        accumulated_reasoning_content = ""
        seq = 0
        finish_reason: Any = None
        stream_usage: TokenUsages | None = None
        # One id for every delta message and the final message of this response.
        message_id = generate_id()

        is_awaitable = inspect.isawaitable(stream)

        # Await stream if necessary
        if is_awaitable:
            stream = await stream

        # Try async iteration
        if stream is not None:
            try:
                async for chunk in iter_with_idle_timeout(stream):
                    reason = self._chunk_finish_reason(chunk)
                    if reason is not None:
                        finish_reason = reason
                    usage = self._chunk_usage(chunk)
                    if usage is not None:
                        stream_usage = usage
                    accumulated_content, accumulated_reasoning_content, tool_calls, seq, message = (
                        self._process_chunk(
                            chunk,
                            seq,
                            accumulated_content,
                            accumulated_reasoning_content,
                            tool_calls,
                            tool_ids,
                            message_id,
                        )
                    )

                    if message:
                        media_blocks.extend(
                            block
                            for block in message.content
                            if isinstance(block, AudioBlock | ImageBlock | VideoBlock)
                        )
                        yield message
            except Exception as e:
                logger.error("Google GenAI stream error: %s", e)
                raise

        # After streaming, yield final message
        metadata = meta or {}
        metadata["provider"] = "google_genai"
        metadata["node_name"] = node_name
        metadata["thread_id"] = config.get("thread_id")
        if finish_reason is not None:
            metadata["finish_reason"] = str(getattr(finish_reason, "name", finish_reason))
            mark_stop_issue(metadata, finish_reason, "Google GenAI")

        blocks = []
        if accumulated_reasoning_content:
            blocks.append(ReasoningBlock(summary=accumulated_reasoning_content))
        if accumulated_content:
            blocks.append(TextBlock(text=accumulated_content))
        if tool_calls:
            for tc in tool_calls:
                func_data = tc.get("function", {})
                args_str = func_data.get("arguments", "{}")
                args, _ = parse_tool_arguments(args_str, tool_name=func_data.get("name", ""))
                blocks.append(
                    ToolCallBlock(
                        name=func_data.get("name", ""),
                        args=args,
                        id=tc.get("id", ""),
                    )
                )

        logger.debug(
            "Stream complete - Content: %s  Reasoning: %s Tool Calls: %s",
            accumulated_content,
            accumulated_reasoning_content,
            len(tool_calls),
        )
        message = Message(
            role="assistant",
            message_id=message_id,
            content=order_blocks([*blocks, *media_blocks]),
            delta=False,
            tools_calls=tool_calls if tool_calls else None,
            metadata=metadata,
            **({"usages": stream_usage} if stream_usage is not None else {}),
        )
        yield message

    async def convert_streaming_response(  # type: ignore
        self,
        config: dict,
        node_name: str,
        response: Any,
        meta: dict | None = None,
    ) -> AsyncGenerator[Message]:
        """
        Convert a Google GenAI streaming or standard response to Message(s).

        Args:
            config (dict): Node configuration parameters.
            node_name (str): Name of the node processing the response.
            response (Any): The Google GenAI response object (stream or standard).
            meta (dict | None): Optional metadata for conversion.

        Yields:
            Message: Converted message(s) from the response.

        Raises:
            ImportError: If google-genai is not installed.
            Exception: If response type is unsupported.
        """
        # Note: Import check removed to allow for mocking in tests
        # Check if it's a standard response
        if HAS_GOOGLE_GENAI and isinstance(response, _generate_content_response()):
            message = await self.convert_response(cast("GenerateContentResponse", response))
            yield message
        else:
            # Assume it's a stream
            async for event in self._handle_stream(
                config or {},
                node_name or "",
                response,
                meta,
            ):
                yield event
