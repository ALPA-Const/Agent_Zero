"""Tests for python/helpers/video_generator.py"""

import os
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from python.helpers import video_generator as vg


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
@pytest.fixture
def four_images(tmp_path):
    """Create 4 small colored frames."""
    from PIL import Image
    paths = []
    for i, color in enumerate(["red", "green", "blue", "yellow"]):
        img = Image.new("RGB", (160, 120), color)
        p = tmp_path / f"frame_{i}.png"
        img.save(str(p))
        paths.append(str(p))
    return paths


# ---------------------------------------------------------------------------
# FFmpeg availability
# ---------------------------------------------------------------------------
class TestFFmpegDetection:
    def test_is_ffmpeg_available(self):
        result = vg.is_ffmpeg_available()
        assert isinstance(result, bool)


# ---------------------------------------------------------------------------
# GIF Creation
# ---------------------------------------------------------------------------
class TestGifCreation:
    def test_create_gif(self, four_images, tmp_path):
        out = str(tmp_path / "test.gif")
        result = vg.create_gif_from_images(four_images, out, duration_ms=100)
        assert result == out
        assert os.path.isfile(out)
        assert os.path.getsize(out) > 0

    def test_create_gif_with_resize(self, four_images, tmp_path):
        out = str(tmp_path / "small.gif")
        vg.create_gif_from_images(four_images, out, width=80, height=60)
        assert os.path.isfile(out)

    def test_empty_paths_raises(self, tmp_path):
        with pytest.raises(ValueError, match="No image paths"):
            vg.create_gif_from_images([], str(tmp_path / "empty.gif"))

    def test_missing_files_raises(self, tmp_path):
        with pytest.raises(ValueError, match="No valid images"):
            vg.create_gif_from_images(
                [str(tmp_path / "nonexistent.png")],
                str(tmp_path / "bad.gif"),
            )


# ---------------------------------------------------------------------------
# Video from images (requires ffmpeg)
# ---------------------------------------------------------------------------
class TestVideoFromImages:
    @pytest.mark.skipif(not vg.is_ffmpeg_available(), reason="ffmpeg not installed")
    def test_create_mp4(self, four_images, tmp_path):
        out = str(tmp_path / "test.mp4")
        result = vg.create_video_from_images(four_images, out, fps=10)
        assert result == out
        assert os.path.isfile(out)
        assert os.path.getsize(out) > 0

    @pytest.mark.skipif(not vg.is_ffmpeg_available(), reason="ffmpeg not installed")
    def test_create_with_crossfade(self, four_images, tmp_path):
        out = str(tmp_path / "crossfade.mp4")
        vg.create_video_from_images(
            four_images, out, fps=10, transition="crossfade", transition_frames=5
        )
        assert os.path.isfile(out)

    def test_empty_paths_raises(self, tmp_path):
        with pytest.raises(ValueError, match="No image paths"):
            vg.create_video_from_images([], str(tmp_path / "empty.mp4"))


# ---------------------------------------------------------------------------
# Video info (requires ffmpeg)
# ---------------------------------------------------------------------------
class TestVideoInfo:
    @pytest.mark.skipif(not vg.is_ffmpeg_available(), reason="ffmpeg not installed")
    def test_get_info(self, four_images, tmp_path):
        # First create a video
        vid = str(tmp_path / "info_test.mp4")
        vg.create_video_from_images(four_images, vid, fps=10)

        info = vg.get_video_info(vid)
        assert "file_size_mb" in info
        assert info["file_size_mb"] > 0

    def test_missing_file_raises(self):
        with pytest.raises(FileNotFoundError):
            vg.get_video_info("/nonexistent/video.mp4")


# ---------------------------------------------------------------------------
# Slideshow
# ---------------------------------------------------------------------------
class TestSlideshow:
    @pytest.mark.skipif(not vg.is_ffmpeg_available(), reason="ffmpeg not installed")
    def test_create_slideshow(self, four_images, tmp_path):
        slides = [
            {"type": "title", "text": "Welcome", "subtitle": "A Test", "duration": 1.0},
            {"type": "image", "path": four_images[0], "duration": 1.0},
            {"type": "text", "text": "Some explanation text here", "duration": 1.0},
            {"type": "image", "path": four_images[1], "duration": 1.0},
        ]
        out = str(tmp_path / "slideshow.mp4")
        result = vg.create_slideshow(slides, out, fps=10, width=320, height=240)
        assert result == out
        assert os.path.isfile(out)


# ---------------------------------------------------------------------------
# Trim / Concat / Convert (requires ffmpeg + video)
# ---------------------------------------------------------------------------
class TestVideoEditing:
    @pytest.mark.skipif(not vg.is_ffmpeg_available(), reason="ffmpeg not installed")
    def test_trim_video(self, four_images, tmp_path):
        vid = str(tmp_path / "to_trim.mp4")
        vg.create_video_from_images(four_images, vid, fps=10)
        out = str(tmp_path / "trimmed.mp4")
        result = vg.trim_video(vid, out, start_seconds=0, duration_seconds=1)
        assert os.path.isfile(out)

    @pytest.mark.skipif(not vg.is_ffmpeg_available(), reason="ffmpeg not installed")
    def test_convert_video(self, four_images, tmp_path):
        vid = str(tmp_path / "to_convert.mp4")
        vg.create_video_from_images(four_images, vid, fps=10)
        out = str(tmp_path / "converted.webm")
        result = vg.convert_video(vid, out)
        assert os.path.isfile(out)

    @pytest.mark.skipif(not vg.is_ffmpeg_available(), reason="ffmpeg not installed")
    def test_extract_frames(self, four_images, tmp_path):
        vid = str(tmp_path / "for_frames.mp4")
        vg.create_video_from_images(four_images, vid, fps=10)
        frame_dir = str(tmp_path / "frames")
        frames = vg.extract_frames(vid, frame_dir, fps=5, max_frames=10)
        assert len(frames) > 0
        assert all(os.path.isfile(f) for f in frames)
