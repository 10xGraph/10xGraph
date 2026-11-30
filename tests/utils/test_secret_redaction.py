"""Tests for secret redaction in logging utilities."""

import io
import logging
import sys

import pytest

from tenxgraph.utils.logging import (
    SecretRedactionFilter,
    install_secret_redaction,
    mask_secrets,
)


class TestMaskSecrets:
    """Unit tests for the mask_secrets() pure function."""

    @pytest.mark.parametrize(
        "secret",
        [
            "sk-abcdefghijklmnopqrstuvwxyz0123",
            "sk-proj-abcdEFGH1234ijklMNOP5678qrst",
            "AIzaSyA1234567890abcdefghijklmnopqrstuvw",
            "ghp_0123456789abcdefghijklmnopqrstuvwx",
            "xoxb-1234567890-abcdEFGHijkl",
            "AKIAIOSFODNN7EXAMPLE",
        ],
    )
    def test_known_key_formats_are_redacted(self, secret):
        out = mask_secrets(f"using credential {secret} now")
        assert secret not in out
        assert "***REDACTED***" in out

    def test_bearer_token_redacted_keeps_scheme(self):
        out = mask_secrets("Authorization: Bearer abc.def.ghi-123")
        assert "abc.def.ghi-123" not in out
        assert "Bearer ***REDACTED***" in out

    def test_key_value_redacts_value_keeps_key(self):
        out = mask_secrets('{"api_key": "super-secret-value-123"}')
        assert "super-secret-value-123" not in out
        assert "api_key" in out
        assert "***REDACTED***" in out

    def test_signed_url_query_token_redacted(self):
        url = "https://storage.example.com/blob/abc?X-Amz-Signature=deadbeefcafe&expires=99"
        out = mask_secrets(url)
        assert "deadbeefcafe" not in out
        assert "***REDACTED***" in out
        # Non-secret query params are preserved
        assert "expires=99" in out

    @pytest.mark.parametrize(
        ("dsn", "kept"),
        [
            ("postgresql://app:S3cretPw@db/app", "postgresql://app:***REDACTED***@db/app"),
            ("redis://:S3cretPw@redis:6379/0", "redis://:***REDACTED***@redis:6379/0"),
            (
                "postgresql+asyncpg://u:S3cretPw@h:5432/d",
                "postgresql+asyncpg://u:***REDACTED***@h:5432/d",
            ),
        ],
    )
    def test_dsn_password_redacted_keeps_scheme_user_host(self, dsn, kept):
        assert mask_secrets(f"connect failed to {dsn} now") == f"connect failed to {kept} now"

    def test_url_with_port_and_no_userinfo_is_unchanged(self):
        text = "GET http://host:8080/path and redis://redis:6379/0"
        assert mask_secrets(text) == text

    def test_plain_text_is_unchanged(self):
        text = "Switching to fallback model gemini-2.5-flash (provider=google)"
        assert mask_secrets(text) == text

    def test_empty_string(self):
        assert mask_secrets("") == ""


class TestSecretRedactionFilter:
    """The logging.Filter integration."""

    def test_filter_redacts_record_message(self):
        record = logging.LogRecord(
            name="tenxgraph.test",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="key sk-abcdefghijklmnopqrstuvwxyz0123 leaked",
            args=(),
            exc_info=None,
        )
        assert SecretRedactionFilter().filter(record) is True
        assert "sk-abcdefghijklmnopqrstuvwxyz0123" not in record.getMessage()
        assert "***REDACTED***" in record.getMessage()

    def test_filter_redacts_args_interpolated_message(self):
        record = logging.LogRecord(
            name="tenxgraph.test",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="token=%s",
            args=("Bearer secret-token-value",),
            exc_info=None,
        )
        SecretRedactionFilter().filter(record)
        assert "secret-token-value" not in record.getMessage()

    def test_install_attaches_filter_to_handlers(self):
        log = logging.getLogger("tenxgraph.test.install")
        handler = logging.StreamHandler()
        log.addHandler(handler)
        try:
            redactor = install_secret_redaction("tenxgraph.test.install")
            assert redactor in log.filters
            assert redactor in handler.filters
        finally:
            log.removeHandler(handler)
            log.filters.clear()


def _log_through_handler(exc: BaseException) -> str:
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(message)s"))
    handler.addFilter(SecretRedactionFilter())
    log = logging.getLogger("tenxgraph.test.traceback")
    log.addHandler(handler)
    log.propagate = False
    try:
        try:
            raise exc
        except type(exc):
            log.exception("connect failed")
    finally:
        log.removeHandler(handler)
        log.propagate = True
    return stream.getvalue()


class TestTracebackRedaction:
    def test_handler_prints_masked_exception_text(self):
        out = _log_through_handler(ConnectionError("postgresql://app:S3cretPw@db/app refused"))
        assert "S3cretPw" not in out
        assert "postgresql://app:***REDACTED***@db/app refused" in out
        assert "Traceback (most recent call last)" in out

    def test_traceback_without_secret_is_left_to_the_formatter(self):
        record = logging.LogRecord("t", logging.ERROR, __file__, 1, "boom", (), None)
        try:
            raise ValueError("nothing secret")
        except ValueError:
            record.exc_info = sys.exc_info()
        SecretRedactionFilter().filter(record)
        assert record.exc_text is None
