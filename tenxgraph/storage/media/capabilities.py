"""Provider-aware media capabilities.

Defines the internal capability system that determines how media (images,
documents, audio, video) should be transported to each AI provider. There
is one entry per provider, not per model: model-specific limits are the
developer's responsibility, and the provider returns its own error for a
model that cannot take an image.

This module is **not** a user-facing API. It drives the resolution fallback
chain used internally by the media resolver and provider converters.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum


logger = logging.getLogger("tenxgraph.media.capabilities")


class MediaTransportMode(str, Enum):
    """How media should be delivered to a provider/model."""

    remote_url = "remote_url"
    """Send a public/signed URL directly (e.g. OpenAI image_url)."""

    provider_file = "provider_file"
    """Upload via provider-native file API (e.g. Google File API)."""

    inline_bytes = "inline_bytes"
    """Send raw bytes inline (e.g. base64 data URI, Part.from_bytes)."""

    unsupported = "unsupported"
    """The provider does not support this media type at all."""


@dataclass(frozen=True, slots=True)
class ModelMediaCapabilities:
    """Describes what media transports a provider supports.

    Attributes:
        provider: Provider identifier (e.g. "openai", "google").
        transport_order: Ordered list of preferred transport modes per
            media type.  The resolver tries these in order until one
            succeeds.  If the list contains only ``unsupported``, the
            model cannot handle that media type.
        accepts_external_urls: Whether the provider accepts arbitrary
            external ``https://`` URLs directly.
        supports_provider_file: Whether the provider has a native file
            upload API (e.g. Google File API).
        can_convert_internal_to_remote: Whether internal storage URLs
            (``graph://media/...``) can be converted to public/signed
            remote URLs.
    """

    provider: str
    transport_order: dict[str, list[MediaTransportMode]] = field(
        default_factory=dict,
    )
    accepts_external_urls: bool = False
    supports_provider_file: bool = False
    can_convert_internal_to_remote: bool = False

    def supports_media_type(self, media_type: str) -> bool:
        """Return True if this provider supports the given media type."""
        modes = self.transport_order.get(media_type)
        if modes is None:
            return False
        return modes != [MediaTransportMode.unsupported]

    def get_transport_order(self, media_type: str) -> list[MediaTransportMode]:
        """Return the transport preference order for a media type."""
        return self.transport_order.get(media_type, [MediaTransportMode.unsupported])


# ---------------------------------------------------------------------------
# Default capabilities, one entry per provider
# ---------------------------------------------------------------------------

_DEFAULT_CAPABILITIES: dict[str, ModelMediaCapabilities] = {
    "openai": ModelMediaCapabilities(
        provider="openai",
        transport_order={
            "image": [MediaTransportMode.remote_url, MediaTransportMode.inline_bytes],
        },
        accepts_external_urls=True,
        supports_provider_file=True,
        can_convert_internal_to_remote=True,
    ),
    "google": ModelMediaCapabilities(
        provider="google",
        transport_order={
            "image": [MediaTransportMode.provider_file, MediaTransportMode.inline_bytes],
        },
        accepts_external_urls=False,
        supports_provider_file=True,
        can_convert_internal_to_remote=False,
    ),
}


def get_capabilities(provider: str, model: str) -> ModelMediaCapabilities:
    """Look up media capabilities for a provider.

    Args:
        provider: Provider identifier (e.g. "openai", "google").
        model: Model name. Used only in the warning for an unknown provider;
            capabilities do not vary per model.

    Returns:
        The provider's ``ModelMediaCapabilities`` entry.  For an unknown
        provider, returns an entry that treats all media as ``unsupported``
        and logs a warning.
    """
    cap = _DEFAULT_CAPABILITIES.get(provider)
    if cap is not None:
        return cap

    logger.warning(
        "No media capabilities for provider=%r (model=%r). Treating all media as unsupported.",
        provider,
        model,
    )

    return ModelMediaCapabilities(
        provider=provider,
        transport_order={
            "image": [MediaTransportMode.unsupported],
        },
        accepts_external_urls=False,
        supports_provider_file=False,
        can_convert_internal_to_remote=False,
    )
