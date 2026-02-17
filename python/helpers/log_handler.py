# log_handler.py — Structured Logging for Agent Zero
#
# Provides a centralized, structured logging system with:
# - JSON-formatted log output for machine parsing
# - Human-readable console output via PrintStyle integration
# - Log levels with filtering
# - Contextual fields (agent, context, request ID)
# - File rotation and retention
# - Performance metrics logging

import json
import logging
import logging.handlers
import os
import time
import uuid
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any

from python.helpers.print_style import PrintStyle

# ---------------------------------------------------------------------------
# Context variables — propagated through async call chains
# ---------------------------------------------------------------------------
_request_id: ContextVar[str] = ContextVar("request_id", default="")
_agent_name: ContextVar[str] = ContextVar("agent_name", default="")
_context_id: ContextVar[str] = ContextVar("context_id", default="")


def set_request_context(
    request_id: str | None = None,
    agent_name: str | None = None,
    context_id: str | None = None,
) -> None:
    """Set contextual fields that are attached to every log entry."""
    if request_id is not None:
        _request_id.set(request_id)
    if agent_name is not None:
        _agent_name.set(agent_name)
    if context_id is not None:
        _context_id.set(context_id)


def new_request_id() -> str:
    """Generate and set a new request ID. Returns the ID."""
    rid = uuid.uuid4().hex[:12]
    _request_id.set(rid)
    return rid


# ---------------------------------------------------------------------------
# Structured JSON formatter
# ---------------------------------------------------------------------------
class StructuredFormatter(logging.Formatter):
    """Emit log records as single-line JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }

        # Contextual fields
        if rid := _request_id.get(""):
            entry["request_id"] = rid
        if aname := _agent_name.get(""):
            entry["agent"] = aname
        if cid := _context_id.get(""):
            entry["context_id"] = cid

        # Extra structured data passed via `extra={"data": {...}}`
        if hasattr(record, "data") and record.data:  # type: ignore[attr-defined]
            entry["data"] = record.data  # type: ignore[attr-defined]

        # Exception info
        if record.exc_info and record.exc_info[1]:
            entry["error"] = {
                "type": type(record.exc_info[1]).__name__,
                "message": str(record.exc_info[1]),
            }

        # Source location (for DEBUG level)
        if record.levelno <= logging.DEBUG:
            entry["source"] = f"{record.pathname}:{record.lineno}"

        return json.dumps(entry, default=str, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Console formatter — human-readable with colors
# ---------------------------------------------------------------------------
class ConsoleFormatter(logging.Formatter):
    """Human-readable format for terminal output."""

    LEVEL_COLORS = {
        "DEBUG": "#888888",
        "INFO": "#3498DB",
        "WARNING": "#F39C12",
        "ERROR": "#E74C3C",
        "CRITICAL": "#C0392B",
    }

    def format(self, record: logging.LogRecord) -> str:
        ts = datetime.fromtimestamp(record.created).strftime("%H:%M:%S")
        ctx = ""
        if rid := _request_id.get(""):
            ctx += f" [{rid}]"
        if aname := _agent_name.get(""):
            ctx += f" ({aname})"
        return f"{ts} {record.levelname:<8}{ctx} {record.getMessage()}"


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
_initialized = False


def setup_logging(
    log_dir: str = "logs",
    level: str = "INFO",
    max_bytes: int = 10 * 1024 * 1024,  # 10 MB
    backup_count: int = 5,
    json_output: bool = True,
    console_output: bool = True,
) -> logging.Logger:
    """
    Initialize the Agent Zero logging system.

    Call once at startup. Returns the root 'agent_zero' logger.
    All modules should use `get_logger(__name__)` to get a child logger.
    """
    global _initialized
    if _initialized:
        return logging.getLogger("agent_zero")

    os.makedirs(log_dir, exist_ok=True)

    root_logger = logging.getLogger("agent_zero")
    root_logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    root_logger.propagate = False

    # JSON file handler
    if json_output:
        file_handler = logging.handlers.RotatingFileHandler(
            os.path.join(log_dir, "agent_zero.jsonl"),
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        file_handler.setFormatter(StructuredFormatter())
        root_logger.addHandler(file_handler)

    # Console handler
    if console_output:
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(ConsoleFormatter())
        console_handler.setLevel(getattr(logging, level.upper(), logging.INFO))
        root_logger.addHandler(console_handler)

    # Error-only file
    error_handler = logging.handlers.RotatingFileHandler(
        os.path.join(log_dir, "errors.jsonl"),
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding="utf-8",
    )
    error_handler.setLevel(logging.ERROR)
    error_handler.setFormatter(StructuredFormatter())
    root_logger.addHandler(error_handler)

    _initialized = True
    root_logger.info("Logging initialized", extra={"data": {"level": level, "log_dir": log_dir}})
    return root_logger


def get_logger(name: str) -> logging.Logger:
    """
    Get a child logger under the 'agent_zero' namespace.

    Usage:
        from python.helpers.log_handler import get_logger
        logger = get_logger(__name__)
        logger.info("Something happened", extra={"data": {"key": "value"}})
    """
    return logging.getLogger(f"agent_zero.{name}")


# ---------------------------------------------------------------------------
# Performance / timing helpers
# ---------------------------------------------------------------------------
class PerfTimer:
    """Context manager for measuring and logging execution time."""

    def __init__(self, operation: str, logger: logging.Logger | None = None, level: int = logging.DEBUG):
        self.operation = operation
        self.logger = logger or get_logger("perf")
        self.level = level
        self.start_time = 0.0
        self.duration_ms = 0.0

    def __enter__(self) -> "PerfTimer":
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type: type | None, exc_val: BaseException | None, exc_tb: Any) -> None:
        self.duration_ms = (time.perf_counter() - self.start_time) * 1000
        self.logger.log(
            self.level,
            f"{self.operation} completed in {self.duration_ms:.1f}ms",
            extra={"data": {"operation": self.operation, "duration_ms": round(self.duration_ms, 1)}},
        )


# ---------------------------------------------------------------------------
# Audit log — for security-relevant events
# ---------------------------------------------------------------------------
_audit_logger: logging.Logger | None = None


def get_audit_logger() -> logging.Logger:
    """Get the audit logger for security-relevant events (login, permission changes, etc.)."""
    global _audit_logger
    if _audit_logger is None:
        _audit_logger = logging.getLogger("agent_zero.audit")
        os.makedirs("logs", exist_ok=True)
        handler = logging.handlers.RotatingFileHandler(
            "logs/audit.jsonl",
            maxBytes=10 * 1024 * 1024,
            backupCount=10,
            encoding="utf-8",
        )
        handler.setFormatter(StructuredFormatter())
        _audit_logger.addHandler(handler)
        _audit_logger.setLevel(logging.INFO)
    return _audit_logger


def audit_log(event: str, **details: Any) -> None:
    """Log a security-relevant event to the audit log."""
    logger = get_audit_logger()
    logger.info(event, extra={"data": details})
