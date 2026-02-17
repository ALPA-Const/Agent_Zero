"""Shared test fixtures and configuration for the Agent Zero test suite."""

import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

# ---------------------------------------------------------------------------
# Ensure project root is on sys.path for all tests
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture
def tmp_work_dir(tmp_path: Path) -> Path:
    """Provide a temporary working directory for file-based tests."""
    work = tmp_path / "work_dir"
    work.mkdir()
    return work


@pytest.fixture
def sample_image(tmp_path: Path) -> Path:
    """Create a minimal 10x10 red PNG for image tests."""
    from PIL import Image

    img = Image.new("RGB", (10, 10), "red")
    path = tmp_path / "sample.png"
    img.save(str(path))
    return path


@pytest.fixture
def sample_images(tmp_path: Path) -> list[Path]:
    """Create multiple small test images for sequence tests."""
    from PIL import Image

    paths = []
    colors = ["red", "green", "blue", "yellow"]
    for i, color in enumerate(colors):
        img = Image.new("RGB", (100, 100), color)
        path = tmp_path / f"img_{i}.png"
        img.save(str(path))
        paths.append(path)
    return paths


@pytest.fixture
def mock_agent():
    """Provide a lightweight mock Agent for tool tests."""
    agent = MagicMock()
    agent.agent_name = "test_agent"
    agent.context = MagicMock()
    agent.context.log = MagicMock()
    agent.hist_add_message = MagicMock()
    agent.hist_add_tool_result = MagicMock()
    return agent


@pytest.fixture
def mock_socketio():
    """Provide a mock Socket.IO server."""
    server = MagicMock()
    server.emit = AsyncMock()
    server.disconnect = AsyncMock()
    return server
