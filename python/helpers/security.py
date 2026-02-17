import html
import os
import re
import time
import threading
import unicodedata
from collections import defaultdict
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Final, Optional

from flask import Flask, Request, Response, request, abort


# ===========================================================================
# Original filename sanitization
# ===========================================================================

# Forbidden characters:
# Linux/Unix: / and NULL byte
# Windows: < > : " / \ | ? * and ASCII control characters (0-31)
# Shell-sensitive: ~ to prevent accidental home directory access
FORBIDDEN_CHARS_RE: Final = re.compile(r'[<>:"|?*~/\\\x00-\x1f\x7f]')

# Windows reserved filenames
WINDOWS_RESERVED: Final = frozenset({
    "CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$",
    "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
    "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9"
})

FILENAME_MAX_LENGTH: Final = 255

def safe_filename(filename: str) -> Optional[str]:
    # Normalize Unicode (NFC)
    filename = unicodedata.normalize("NFC", str(filename))
    # Replace forbidden chars
    filename = FORBIDDEN_CHARS_RE.sub("_", filename)
    # Remove leading/trailing spaces and trailing dots
    filename = filename.lstrip(" ").rstrip(". ")

    path = Path(filename)
    suffixes = ''.join(path.suffixes)
    stem = path.name[:-len(suffixes)] if suffixes else path.name

    # Check Windows reserved names
    if stem.upper() in WINDOWS_RESERVED:
        filename = f"{stem}-{suffixes}"

    # Truncate if too long
    if len(filename) > FILENAME_MAX_LENGTH:
        max_stem_len = FILENAME_MAX_LENGTH - len(suffixes)
        if max_stem_len > 0:
            # Truncate filename
            stem = stem[:max_stem_len]
            filename = stem + suffixes
        else:
            # Extension is too long, truncate everything
            filename = filename[:FILENAME_MAX_LENGTH]
    if not filename:
        return None
    return filename


# ===========================================================================
# Security Headers Middleware
# ===========================================================================
def apply_security_headers(app: Flask) -> None:
    """
    Register an after_request hook that adds security headers to every response.
    Call once during app initialization.
    """

    @app.after_request
    def _add_security_headers(response: Response) -> Response:
        # Prevent MIME-type sniffing
        response.headers.setdefault("X-Content-Type-Options", "nosniff")

        # Clickjacking protection
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")

        # XSS protection (legacy browsers)
        response.headers.setdefault("X-XSS-Protection", "1; mode=block")

        # Referrer policy — don't leak full URL to third parties
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")

        # Permissions policy — restrict browser features
        response.headers.setdefault(
            "Permissions-Policy",
            "camera=(), microphone=(self), geolocation=(), payment=()",
        )

        # Cache control for API responses
        if request.path.startswith("/api/") or request.is_json:
            response.headers.setdefault("Cache-Control", "no-store, no-cache, must-revalidate")
            response.headers.setdefault("Pragma", "no-cache")

        # Strict Transport Security (only if behind HTTPS)
        if request.is_secure or request.headers.get("X-Forwarded-Proto") == "https":
            response.headers.setdefault(
                "Strict-Transport-Security",
                "max-age=31536000; includeSubDomains",
            )

        return response

    return None


# ===========================================================================
# Input Sanitization
# ===========================================================================
def sanitize_html(text: str) -> str:
    """Escape HTML entities to prevent XSS in user-supplied text."""
    return html.escape(text, quote=True)


def sanitize_path(path: str, base_dir: str) -> str | None:
    """
    Validate and sanitize a file path, ensuring it stays within base_dir.
    Returns the resolved absolute path or None if the path escapes base_dir.
    """
    base = os.path.realpath(base_dir)
    resolved = os.path.realpath(os.path.join(base, path))
    if resolved.startswith(base + os.sep) or resolved == base:
        return resolved
    return None


def sanitize_string(text: str, max_length: int = 10_000) -> str:
    """
    General string sanitization:
    - Remove null bytes
    - Limit length
    - Strip control characters (except newline, tab)
    """
    text = text.replace("\x00", "")
    text = re.sub(r"[\x01-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    return text[:max_length]


# ===========================================================================
# HTTP Rate Limiter
# ===========================================================================
class HTTPRateLimiter:
    """
    In-memory per-IP rate limiter for Flask routes.

    Usage:
        limiter = HTTPRateLimiter(requests_per_minute=60)

        @app.route("/api/sensitive")
        @limiter.limit
        def sensitive_endpoint():
            ...
    """

    def __init__(
        self,
        requests_per_minute: int = 60,
        burst: int = 10,
        cleanup_interval: int = 300,
    ):
        self.requests_per_minute = requests_per_minute
        self.burst = burst
        self._requests: dict[str, list[float]] = defaultdict(list)
        self._lock = threading.Lock()
        self._last_cleanup = time.time()
        self._cleanup_interval = cleanup_interval

    def _client_ip(self) -> str:
        """Get the client IP, respecting X-Forwarded-For behind a proxy."""
        forwarded = request.headers.get("X-Forwarded-For")
        if forwarded:
            return forwarded.split(",")[0].strip()
        return request.remote_addr or "unknown"

    def _cleanup(self) -> None:
        """Remove stale entries older than 60 seconds."""
        now = time.time()
        if now - self._last_cleanup < self._cleanup_interval:
            return
        cutoff = now - 60
        stale = [ip for ip, times in self._requests.items() if not times or times[-1] < cutoff]
        for ip in stale:
            del self._requests[ip]
        self._last_cleanup = now

    def is_rate_limited(self) -> bool:
        """Check if the current request should be rate-limited."""
        ip = self._client_ip()
        now = time.time()

        with self._lock:
            self._cleanup()
            window_start = now - 60
            self._requests[ip] = [t for t in self._requests[ip] if t > window_start]

            if len(self._requests[ip]) >= self.requests_per_minute:
                return True

            self._requests[ip].append(now)
            return False

    def limit(self, f: Callable) -> Callable:
        """Decorator to rate-limit a Flask route."""

        @wraps(f)
        def decorated(*args: Any, **kwargs: Any) -> Any:
            if self.is_rate_limited():
                return Response(
                    "Rate limit exceeded. Please try again later.",
                    status=429,
                    headers={"Retry-After": "60"},
                )
            return f(*args, **kwargs)

        return decorated

    def get_stats(self) -> dict[str, Any]:
        """Return current rate limiter stats."""
        with self._lock:
            now = time.time()
            window_start = now - 60
            active = {
                ip: len([t for t in times if t > window_start])
                for ip, times in self._requests.items()
                if any(t > window_start for t in times)
            }
            return {
                "active_clients": len(active),
                "total_tracked_ips": len(self._requests),
                "requests_per_minute_limit": self.requests_per_minute,
                "clients": active,
            }


# ===========================================================================
# IP Allowlist / Blocklist
# ===========================================================================
class IPFilter:
    """
    Simple IP-based access control.

    Usage:
        ip_filter = IPFilter(blocklist=["10.0.0.5"], allowlist=["127.0.0.1"])
        app.before_request(ip_filter.check)
    """

    def __init__(
        self,
        allowlist: list[str] | None = None,
        blocklist: list[str] | None = None,
    ):
        self.allowlist = set(allowlist) if allowlist else None
        self.blocklist = set(blocklist) if blocklist else set()

    def _client_ip(self) -> str:
        forwarded = request.headers.get("X-Forwarded-For")
        if forwarded:
            return forwarded.split(",")[0].strip()
        return request.remote_addr or "unknown"

    def check(self) -> Response | None:
        """Use as a before_request handler."""
        ip = self._client_ip()
        if ip in self.blocklist:
            abort(403)
        if self.allowlist is not None and ip not in self.allowlist:
            abort(403)
        return None


# ===========================================================================
# Content Security Policy builder
# ===========================================================================
def build_csp(
    default_src: str = "'self'",
    script_src: str = "'self' 'unsafe-inline'",
    style_src: str = "'self' 'unsafe-inline'",
    img_src: str = "'self' data: blob:",
    connect_src: str = "'self' ws: wss:",
    font_src: str = "'self'",
    media_src: str = "'self' blob:",
    frame_ancestors: str = "'self'",
) -> str:
    """Build a Content-Security-Policy header value."""
    parts = [
        f"default-src {default_src}",
        f"script-src {script_src}",
        f"style-src {style_src}",
        f"img-src {img_src}",
        f"connect-src {connect_src}",
        f"font-src {font_src}",
        f"media-src {media_src}",
        f"frame-ancestors {frame_ancestors}",
    ]
    return "; ".join(parts)
