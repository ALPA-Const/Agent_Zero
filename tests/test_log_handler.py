"""Tests for python/helpers/log_handler.py"""

import json
import logging
import os
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from python.helpers.log_handler import (
    StructuredFormatter,
    ConsoleFormatter,
    PerfTimer,
    get_logger,
    set_request_context,
    new_request_id,
    audit_log,
    _request_id,
    _agent_name,
    _context_id,
)


# ---------------------------------------------------------------------------
# StructuredFormatter
# ---------------------------------------------------------------------------
class TestStructuredFormatter:
    def test_basic_format(self):
        formatter = StructuredFormatter()
        record = logging.LogRecord(
            name="test", level=logging.INFO, pathname="test.py",
            lineno=1, msg="hello", args=(), exc_info=None,
        )
        output = formatter.format(record)
        parsed = json.loads(output)
        assert parsed["msg"] == "hello"
        assert parsed["level"] == "INFO"
        assert "ts" in parsed

    def test_with_context(self):
        _request_id.set("abc123")
        _agent_name.set("agent_0")
        _context_id.set("ctx_1")

        formatter = StructuredFormatter()
        record = logging.LogRecord(
            name="test", level=logging.INFO, pathname="test.py",
            lineno=1, msg="with context", args=(), exc_info=None,
        )
        output = formatter.format(record)
        parsed = json.loads(output)
        assert parsed["request_id"] == "abc123"
        assert parsed["agent"] == "agent_0"
        assert parsed["context_id"] == "ctx_1"

        # Clean up
        _request_id.set("")
        _agent_name.set("")
        _context_id.set("")

    def test_with_extra_data(self):
        formatter = StructuredFormatter()
        record = logging.LogRecord(
            name="test", level=logging.INFO, pathname="test.py",
            lineno=1, msg="data test", args=(), exc_info=None,
        )
        record.data = {"key": "value"}  # type: ignore[attr-defined]
        output = formatter.format(record)
        parsed = json.loads(output)
        assert parsed["data"]["key"] == "value"


# ---------------------------------------------------------------------------
# ConsoleFormatter
# ---------------------------------------------------------------------------
class TestConsoleFormatter:
    def test_basic_format(self):
        formatter = ConsoleFormatter()
        record = logging.LogRecord(
            name="test", level=logging.INFO, pathname="test.py",
            lineno=1, msg="console message", args=(), exc_info=None,
        )
        output = formatter.format(record)
        assert "INFO" in output
        assert "console message" in output


# ---------------------------------------------------------------------------
# Context management
# ---------------------------------------------------------------------------
class TestContextManagement:
    def test_set_request_context(self):
        set_request_context(request_id="r1", agent_name="a1", context_id="c1")
        assert _request_id.get() == "r1"
        assert _agent_name.get() == "a1"
        assert _context_id.get() == "c1"
        # Clean up
        _request_id.set("")
        _agent_name.set("")
        _context_id.set("")

    def test_new_request_id(self):
        rid = new_request_id()
        assert len(rid) == 12
        assert _request_id.get() == rid
        _request_id.set("")


# ---------------------------------------------------------------------------
# PerfTimer
# ---------------------------------------------------------------------------
class TestPerfTimer:
    def test_timing(self):
        import time
        with PerfTimer("test_op") as timer:
            time.sleep(0.01)
        assert timer.duration_ms >= 5  # at least some time passed


# ---------------------------------------------------------------------------
# get_logger
# ---------------------------------------------------------------------------
class TestGetLogger:
    def test_returns_child_logger(self):
        logger = get_logger("test_module")
        assert logger.name == "agent_zero.test_module"
        assert isinstance(logger, logging.Logger)
