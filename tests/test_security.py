"""Tests for python/helpers/security.py"""

import os
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from python.helpers.security import (
    safe_filename,
    sanitize_html,
    sanitize_path,
    sanitize_string,
    build_csp,
    HTTPRateLimiter,
    IPFilter,
)


# ---------------------------------------------------------------------------
# safe_filename (original)
# ---------------------------------------------------------------------------
class TestSafeFilename:
    def test_normal_filename(self):
        assert safe_filename("hello.txt") == "hello.txt"

    def test_path_traversal(self):
        result = safe_filename("../../etc/passwd")
        assert result is not None
        assert "/" not in result
        assert "\\" not in result

    def test_windows_reserved(self):
        result = safe_filename("CON.txt")
        assert result is not None

    def test_empty_after_sanitize(self):
        result = safe_filename("...")
        assert result is None


# ---------------------------------------------------------------------------
# sanitize_html
# ---------------------------------------------------------------------------
class TestSanitizeHtml:
    def test_escapes_html(self):
        assert sanitize_html("<script>alert('xss')</script>") == "&lt;script&gt;alert(&#x27;xss&#x27;)&lt;/script&gt;"

    def test_escapes_quotes(self):
        assert sanitize_html('"hello"') == "&quot;hello&quot;"

    def test_plain_text_unchanged(self):
        assert sanitize_html("hello world") == "hello world"


# ---------------------------------------------------------------------------
# sanitize_path
# ---------------------------------------------------------------------------
class TestSanitizePath:
    def test_valid_subpath(self, tmp_path):
        base = str(tmp_path)
        result = sanitize_path("subdir/file.txt", base)
        assert result is not None
        assert result.startswith(base)

    def test_path_traversal_blocked(self, tmp_path):
        base = str(tmp_path)
        result = sanitize_path("../../etc/passwd", base)
        assert result is None

    def test_exact_base_allowed(self, tmp_path):
        base = str(tmp_path)
        result = sanitize_path(".", base)
        assert result == base


# ---------------------------------------------------------------------------
# sanitize_string
# ---------------------------------------------------------------------------
class TestSanitizeString:
    def test_removes_null_bytes(self):
        assert "\x00" not in sanitize_string("hello\x00world")

    def test_removes_control_chars(self):
        result = sanitize_string("hello\x01\x02world")
        assert "\x01" not in result
        assert "\x02" not in result

    def test_preserves_newlines_and_tabs(self):
        result = sanitize_string("hello\n\tworld")
        assert "\n" in result
        assert "\t" in result

    def test_length_limit(self):
        result = sanitize_string("a" * 20000, max_length=100)
        assert len(result) == 100


# ---------------------------------------------------------------------------
# build_csp
# ---------------------------------------------------------------------------
class TestBuildCSP:
    def test_default_csp(self):
        csp = build_csp()
        assert "default-src 'self'" in csp
        assert "script-src" in csp
        assert "frame-ancestors 'self'" in csp

    def test_custom_csp(self):
        csp = build_csp(img_src="'self' https://cdn.example.com")
        assert "https://cdn.example.com" in csp


# ---------------------------------------------------------------------------
# HTTPRateLimiter (unit-level, no Flask request context)
# ---------------------------------------------------------------------------
class TestHTTPRateLimiter:
    def test_init(self):
        limiter = HTTPRateLimiter(requests_per_minute=30)
        assert limiter.requests_per_minute == 30

    def test_get_stats_empty(self):
        limiter = HTTPRateLimiter()
        stats = limiter.get_stats()
        assert stats["active_clients"] == 0


# ---------------------------------------------------------------------------
# IPFilter
# ---------------------------------------------------------------------------
class TestIPFilter:
    def test_init_with_blocklist(self):
        f = IPFilter(blocklist=["10.0.0.1"])
        assert "10.0.0.1" in f.blocklist

    def test_init_with_allowlist(self):
        f = IPFilter(allowlist=["127.0.0.1"])
        assert "127.0.0.1" in f.allowlist

    def test_init_empty(self):
        f = IPFilter()
        assert f.allowlist is None
        assert len(f.blocklist) == 0
