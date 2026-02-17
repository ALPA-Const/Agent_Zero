# video_generator.py — Elite-level Video Generation & Processing
#
# Provides video creation from image sequences, GIF generation,
# audio+video merging, frame extraction, video info, and basic
# editing — all using imageio + ffmpeg (already available in Docker).

import base64
import io
import math
import os
import shutil
import subprocess
import tempfile
from typing import Any

from PIL import Image, ImageDraw, ImageFont
from python.helpers.print_style import PrintStyle


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_FPS = 24
DEFAULT_WIDTH = 1280
DEFAULT_HEIGHT = 720
SUPPORTED_FORMATS = ("mp4", "avi", "mov", "webm", "gif")


# ---------------------------------------------------------------------------
# Lazy import — imageio is optional
# ---------------------------------------------------------------------------
def _get_imageio():
    import imageio.v3 as iio
    return iio


def _get_imageio_v2():
    import imageio
    return imageio


# ---------------------------------------------------------------------------
# FFmpeg detection
# ---------------------------------------------------------------------------
def _ffmpeg_path() -> str | None:
    """Return ffmpeg path if available."""
    path = shutil.which("ffmpeg")
    return path


def _ffprobe_path() -> str | None:
    path = shutil.which("ffprobe")
    return path


def is_ffmpeg_available() -> bool:
    return _ffmpeg_path() is not None


# ---------------------------------------------------------------------------
# 1. Create video from image sequence
# ---------------------------------------------------------------------------
def create_video_from_images(
    image_paths: list[str],
    output_path: str,
    fps: int = DEFAULT_FPS,
    width: int | None = None,
    height: int | None = None,
    transition: str = "none",
    transition_frames: int = 10,
) -> str:
    """
    Create a video from a list of image files.

    Args:
        image_paths: List of image file paths (in order).
        output_path: Output video file path (.mp4, .avi, .webm, etc.).
        fps: Frames per second.
        width/height: Target resolution (images resized to fit). None = use first image size.
        transition: "none", "fade", or "crossfade".
        transition_frames: Number of frames for transitions.

    Returns:
        The output_path on success.
    """
    if not image_paths:
        raise ValueError("No image paths provided.")

    # Load and normalize images
    frames = []
    target_size = None

    for path in image_paths:
        if not os.path.isfile(path):
            PrintStyle.warning(f"Skipping missing image: {path}")
            continue
        img = Image.open(path).convert("RGB")
        if target_size is None:
            target_size = (width or img.width, height or img.height)
        img = img.resize(target_size, Image.Resampling.LANCZOS)
        frames.append(img)

    if not frames:
        raise ValueError("No valid images found.")

    # Apply transitions
    if transition == "fade" and len(frames) > 1:
        frames = _apply_fade_transition(frames, transition_frames)
    elif transition == "crossfade" and len(frames) > 1:
        frames = _apply_crossfade_transition(frames, transition_frames)
    else:
        # Hold each frame for ~1 second at given fps
        expanded = []
        hold_frames = max(1, fps)
        for f in frames:
            expanded.extend([f] * hold_frames)
        frames = expanded

    # Write video
    _write_video(frames, output_path, fps)
    PrintStyle.standard(f"Video created: {output_path} ({len(frames)} frames at {fps}fps)")
    return output_path


# ---------------------------------------------------------------------------
# 2. Create GIF from images
# ---------------------------------------------------------------------------
def create_gif_from_images(
    image_paths: list[str],
    output_path: str,
    duration_ms: int = 500,
    width: int | None = None,
    height: int | None = None,
    loop: int = 0,
) -> str:
    """
    Create an animated GIF from image files.

    Args:
        image_paths: List of image file paths.
        output_path: Output .gif path.
        duration_ms: Duration per frame in milliseconds.
        width/height: Target size (None = original).
        loop: 0 = infinite loop, N = loop N times.

    Returns:
        The output_path.
    """
    if not image_paths:
        raise ValueError("No image paths provided.")

    pil_frames = []
    target_size = None

    for path in image_paths:
        if not os.path.isfile(path):
            continue
        img = Image.open(path).convert("RGB")
        if target_size is None:
            target_size = (width or img.width, height or img.height)
        img = img.resize(target_size, Image.Resampling.LANCZOS)
        pil_frames.append(img)

    if not pil_frames:
        raise ValueError("No valid images found.")

    pil_frames[0].save(
        output_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=loop,
        optimize=True,
    )
    PrintStyle.standard(f"GIF created: {output_path} ({len(pil_frames)} frames)")
    return output_path


# ---------------------------------------------------------------------------
# 3. Add audio to video
# ---------------------------------------------------------------------------
def merge_audio_video(
    video_path: str,
    audio_path: str,
    output_path: str,
    shortest: bool = True,
) -> str:
    """
    Merge an audio track with a video file using ffmpeg.

    Args:
        video_path: Input video file.
        audio_path: Input audio file (wav, mp3, ogg, etc.).
        output_path: Output video file.
        shortest: End when the shorter stream ends.

    Returns:
        The output_path.
    """
    ffmpeg = _ffmpeg_path()
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found. Install ffmpeg to merge audio/video.")

    cmd = [
        ffmpeg, "-y",
        "-i", video_path,
        "-i", audio_path,
        "-c:v", "copy",
        "-c:a", "aac",
        "-b:a", "192k",
    ]
    if shortest:
        cmd.append("-shortest")
    cmd.append(output_path)

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg merge failed: {result.stderr[:500]}")

    PrintStyle.standard(f"Audio/video merged: {output_path}")
    return output_path


# ---------------------------------------------------------------------------
# 4. Extract frames from video
# ---------------------------------------------------------------------------
def extract_frames(
    video_path: str,
    output_dir: str,
    fps: int | None = None,
    max_frames: int = 100,
    output_format: str = "png",
) -> list[str]:
    """
    Extract frames from a video file.

    Args:
        video_path: Input video path.
        output_dir: Directory to write frame images.
        fps: Extract at this fps (None = original fps).
        max_frames: Maximum number of frames to extract.
        output_format: "png" or "jpg".

    Returns:
        List of extracted frame file paths.
    """
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    os.makedirs(output_dir, exist_ok=True)

    ffmpeg = _ffmpeg_path()
    if ffmpeg and fps:
        # Use ffmpeg for precise fps extraction
        pattern = os.path.join(output_dir, f"frame_%05d.{output_format}")
        cmd = [
            ffmpeg, "-y", "-i", video_path,
            "-vf", f"fps={fps}",
            "-frames:v", str(max_frames),
            pattern,
        ]
        subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        paths = sorted([
            os.path.join(output_dir, f)
            for f in os.listdir(output_dir)
            if f.startswith("frame_") and f.endswith(f".{output_format}")
        ])
        return paths[:max_frames]

    # Fallback: use imageio
    iio = _get_imageio()
    frames = iio.imread(video_path, plugin="pyav")
    paths = []
    step = max(1, len(frames) // max_frames) if len(frames) > max_frames else 1
    for i in range(0, len(frames), step):
        if len(paths) >= max_frames:
            break
        frame_path = os.path.join(output_dir, f"frame_{i:05d}.{output_format}")
        Image.fromarray(frames[i]).save(frame_path)
        paths.append(frame_path)

    PrintStyle.standard(f"Extracted {len(paths)} frames to {output_dir}")
    return paths


# ---------------------------------------------------------------------------
# 5. Get video info / metadata
# ---------------------------------------------------------------------------
def get_video_info(video_path: str) -> dict[str, Any]:
    """
    Get metadata about a video file.

    Returns dict with: duration, width, height, fps, codec, audio_codec, file_size_mb.
    """
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    info: dict[str, Any] = {
        "file_path": video_path,
        "file_size_mb": round(os.path.getsize(video_path) / (1024 * 1024), 2),
    }

    ffprobe = _ffprobe_path()
    if ffprobe:
        try:
            cmd = [
                ffprobe, "-v", "quiet",
                "-print_format", "json",
                "-show_format", "-show_streams",
                video_path,
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            if result.returncode == 0:
                import json
                data = json.loads(result.stdout)
                fmt = data.get("format", {})
                info["duration"] = float(fmt.get("duration", 0))
                info["format_name"] = fmt.get("format_name", "")

                for stream in data.get("streams", []):
                    if stream.get("codec_type") == "video":
                        info["width"] = stream.get("width")
                        info["height"] = stream.get("height")
                        info["codec"] = stream.get("codec_name")
                        # Parse fps from r_frame_rate "30/1"
                        rfr = stream.get("r_frame_rate", "0/1")
                        if "/" in rfr:
                            num, den = rfr.split("/")
                            info["fps"] = round(int(num) / max(int(den), 1), 2)
                    elif stream.get("codec_type") == "audio":
                        info["audio_codec"] = stream.get("codec_name")
                        info["audio_sample_rate"] = stream.get("sample_rate")
        except Exception as e:
            PrintStyle.warning(f"ffprobe error: {e}")

    return info


# ---------------------------------------------------------------------------
# 6. Trim / clip video
# ---------------------------------------------------------------------------
def trim_video(
    video_path: str,
    output_path: str,
    start_seconds: float = 0,
    end_seconds: float | None = None,
    duration_seconds: float | None = None,
) -> str:
    """
    Trim a video to a specific time range using ffmpeg.

    Args:
        video_path: Input video.
        output_path: Output video.
        start_seconds: Start time.
        end_seconds: End time (exclusive with duration_seconds).
        duration_seconds: Duration from start (exclusive with end_seconds).

    Returns:
        output_path.
    """
    ffmpeg = _ffmpeg_path()
    if not ffmpeg:
        raise RuntimeError("ffmpeg required for video trimming.")

    cmd = [ffmpeg, "-y", "-i", video_path, "-ss", str(start_seconds)]
    if duration_seconds is not None:
        cmd.extend(["-t", str(duration_seconds)])
    elif end_seconds is not None:
        cmd.extend(["-to", str(end_seconds)])
    cmd.extend(["-c", "copy", output_path])

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg trim failed: {result.stderr[:500]}")

    PrintStyle.standard(f"Video trimmed: {output_path}")
    return output_path


# ---------------------------------------------------------------------------
# 7. Concatenate videos
# ---------------------------------------------------------------------------
def concatenate_videos(
    video_paths: list[str],
    output_path: str,
) -> str:
    """
    Concatenate multiple videos into one using ffmpeg.

    Args:
        video_paths: List of video file paths (same codec/resolution recommended).
        output_path: Output video path.

    Returns:
        output_path.
    """
    ffmpeg = _ffmpeg_path()
    if not ffmpeg:
        raise RuntimeError("ffmpeg required for video concatenation.")

    if not video_paths:
        raise ValueError("No video paths provided.")

    # Create concat file
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        for vp in video_paths:
            f.write(f"file '{os.path.abspath(vp)}'\n")
        concat_file = f.name

    try:
        cmd = [
            ffmpeg, "-y",
            "-f", "concat", "-safe", "0",
            "-i", concat_file,
            "-c", "copy",
            output_path,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg concat failed: {result.stderr[:500]}")
    finally:
        try:
            os.remove(concat_file)
        except Exception:
            pass

    PrintStyle.standard(f"Videos concatenated: {output_path}")
    return output_path


# ---------------------------------------------------------------------------
# 8. Add text overlay to video
# ---------------------------------------------------------------------------
def add_text_to_video(
    video_path: str,
    output_path: str,
    text: str,
    position: str = "center",
    font_size: int = 48,
    color: str = "white",
    bg_color: str | None = None,
    start_seconds: float = 0,
    duration_seconds: float | None = None,
) -> str:
    """
    Add a text overlay to a video using ffmpeg drawtext filter.

    position: "center", "top", "bottom", "top-left", "top-right", "bottom-left", "bottom-right"
    """
    ffmpeg = _ffmpeg_path()
    if not ffmpeg:
        raise RuntimeError("ffmpeg required for text overlay.")

    pos_map = {
        "center": "x=(w-text_w)/2:y=(h-text_h)/2",
        "top": "x=(w-text_w)/2:y=30",
        "bottom": "x=(w-text_w)/2:y=h-text_h-30",
        "top-left": "x=30:y=30",
        "top-right": "x=w-text_w-30:y=30",
        "bottom-left": "x=30:y=h-text_h-30",
        "bottom-right": "x=w-text_w-30:y=h-text_h-30",
    }
    pos_str = pos_map.get(position, pos_map["center"])

    # Escape special chars for ffmpeg drawtext
    safe_text = text.replace("'", "\\'").replace(":", "\\:")

    filter_str = f"drawtext=text='{safe_text}':fontsize={font_size}:fontcolor={color}:{pos_str}"
    if bg_color:
        filter_str += f":box=1:boxcolor={bg_color}@0.7:boxborderw=10"

    # Time range
    if start_seconds > 0 or duration_seconds is not None:
        enable = f"between(t,{start_seconds},{start_seconds + (duration_seconds or 9999)})"
        filter_str += f":enable='{enable}'"

    cmd = [
        ffmpeg, "-y", "-i", video_path,
        "-vf", filter_str,
        "-c:a", "copy",
        output_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg drawtext failed: {result.stderr[:500]}")

    PrintStyle.standard(f"Text overlay added: {output_path}")
    return output_path


# ---------------------------------------------------------------------------
# 9. Generate slideshow with title cards
# ---------------------------------------------------------------------------
def create_slideshow(
    slides: list[dict[str, Any]],
    output_path: str,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    fps: int = DEFAULT_FPS,
    default_duration: float = 3.0,
) -> str:
    """
    Create a slideshow video with mixed image and title-card slides.

    slides: list of dicts:
        - {"type": "image", "path": str, "duration": float (sec)}
        - {"type": "title", "text": str, "subtitle": str, "bg_color": str, "duration": float}
        - {"type": "text", "text": str, "bg_color": str, "duration": float}

    Returns output_path.
    """
    all_frames: list[Image.Image] = []

    for slide in slides:
        stype = slide.get("type", "image")
        duration = slide.get("duration", default_duration)
        num_frames = max(1, int(duration * fps))

        if stype == "image" and slide.get("path"):
            if not os.path.isfile(slide["path"]):
                PrintStyle.warning(f"Slideshow: missing image {slide['path']}")
                continue
            img = Image.open(slide["path"]).convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
            all_frames.extend([img] * num_frames)

        elif stype == "title":
            img = _create_title_card(
                slide.get("text", ""),
                slide.get("subtitle", ""),
                width, height,
                slide.get("bg_color", "#2C3E50"),
            )
            all_frames.extend([img] * num_frames)

        elif stype == "text":
            img = _create_text_card(
                slide.get("text", ""),
                width, height,
                slide.get("bg_color", "#FFFFFF"),
            )
            all_frames.extend([img] * num_frames)

    if not all_frames:
        raise ValueError("No valid slides provided.")

    _write_video(all_frames, output_path, fps)
    PrintStyle.standard(f"Slideshow created: {output_path} ({len(slides)} slides)")
    return output_path


# ---------------------------------------------------------------------------
# 10. Convert video format
# ---------------------------------------------------------------------------
def convert_video(
    input_path: str,
    output_path: str,
    width: int | None = None,
    height: int | None = None,
    fps: int | None = None,
    video_codec: str | None = None,
    audio_codec: str | None = None,
    bitrate: str | None = None,
) -> str:
    """
    Convert video format / resolution / codec using ffmpeg.

    Returns output_path.
    """
    ffmpeg = _ffmpeg_path()
    if not ffmpeg:
        raise RuntimeError("ffmpeg required for video conversion.")

    cmd = [ffmpeg, "-y", "-i", input_path]

    filters = []
    if width and height:
        filters.append(f"scale={width}:{height}")
    elif width:
        filters.append(f"scale={width}:-2")
    elif height:
        filters.append(f"scale=-2:{height}")

    if fps:
        filters.append(f"fps={fps}")

    if filters:
        cmd.extend(["-vf", ",".join(filters)])

    if video_codec:
        cmd.extend(["-c:v", video_codec])
    if audio_codec:
        cmd.extend(["-c:a", audio_codec])
    if bitrate:
        cmd.extend(["-b:v", bitrate])

    cmd.append(output_path)

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg convert failed: {result.stderr[:500]}")

    PrintStyle.standard(f"Video converted: {output_path}")
    return output_path


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------
def _write_video(frames: list[Image.Image], output_path: str, fps: int) -> None:
    """Write PIL frames to a video file using imageio or ffmpeg."""
    import numpy as np

    ext = output_path.rsplit(".", 1)[-1].lower() if "." in output_path else "mp4"

    if ext == "gif":
        # Use PIL for GIF
        frames[0].save(
            output_path,
            save_all=True,
            append_images=frames[1:],
            duration=int(1000 / fps),
            loop=0,
        )
        return

    # Prefer ffmpeg pipe for mp4/webm — more reliable
    ffmpeg = _ffmpeg_path()
    if ffmpeg:
        w, h = frames[0].size
        codec_map = {"mp4": "libx264", "webm": "libvpx-vp9", "avi": "mpeg4", "mov": "libx264"}
        codec = codec_map.get(ext, "libx264")
        pix_fmt = "yuv420p" if ext in ("mp4", "mov") else "yuv420p"

        cmd = [
            ffmpeg, "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-s", f"{w}x{h}",
            "-pix_fmt", "rgb24",
            "-r", str(fps),
            "-i", "-",
            "-c:v", codec,
            "-pix_fmt", pix_fmt,
            "-preset", "fast",
            output_path,
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        for frame in frames:
            proc.stdin.write(np.array(frame).tobytes())  # type: ignore
        proc.stdin.close()  # type: ignore
        proc.wait(timeout=600)
        if proc.returncode != 0:
            err = proc.stderr.read().decode()[:500]  # type: ignore
            raise RuntimeError(f"ffmpeg write failed: {err}")
        return

    # Fallback: imageio
    imageio = _get_imageio_v2()
    writer = imageio.get_writer(output_path, fps=fps)
    for frame in frames:
        writer.append_data(np.array(frame))
    writer.close()


def _apply_fade_transition(
    frames: list[Image.Image], n_transition: int
) -> list[Image.Image]:
    """Add fade-to-black transitions between frames."""
    import numpy as np
    result: list[Image.Image] = []
    hold = max(1, 24)  # hold each frame ~1s at 24fps

    for i, frame in enumerate(frames):
        result.extend([frame] * hold)
        if i < len(frames) - 1:
            arr = np.array(frame, dtype=np.float32)
            for t in range(n_transition):
                alpha = 1.0 - t / n_transition
                faded = (arr * alpha).astype(np.uint8)
                result.append(Image.fromarray(faded))
            for t in range(n_transition):
                alpha = t / n_transition
                next_arr = np.array(frames[i + 1], dtype=np.float32)
                faded = (next_arr * alpha).astype(np.uint8)
                result.append(Image.fromarray(faded))

    return result


def _apply_crossfade_transition(
    frames: list[Image.Image], n_transition: int
) -> list[Image.Image]:
    """Add crossfade transitions between frames."""
    import numpy as np
    result: list[Image.Image] = []
    hold = max(1, 24)

    for i, frame in enumerate(frames):
        result.extend([frame] * hold)
        if i < len(frames) - 1:
            arr1 = np.array(frame, dtype=np.float32)
            arr2 = np.array(frames[i + 1], dtype=np.float32)
            for t in range(n_transition):
                alpha = t / n_transition
                blended = ((1 - alpha) * arr1 + alpha * arr2).astype(np.uint8)
                result.append(Image.fromarray(blended))

    return result


def _get_font(size: int = 14, bold: bool = False):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for path in candidates:
        if os.path.isfile(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _create_title_card(
    text: str, subtitle: str, width: int, height: int, bg_color: str
) -> Image.Image:
    img = Image.new("RGB", (width, height), bg_color)
    draw = ImageDraw.Draw(img)
    main_font = _get_font(48, bold=True)
    sub_font = _get_font(24)

    bbox = draw.textbbox((0, 0), text, font=main_font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    y_off = (height - th) // 2 - (20 if subtitle else 0)
    draw.text(((width - tw) // 2, y_off), text, fill="#FFFFFF", font=main_font)

    if subtitle:
        bbox2 = draw.textbbox((0, 0), subtitle, font=sub_font)
        stw = bbox2[2] - bbox2[0]
        draw.text(((width - stw) // 2, y_off + th + 15), subtitle, fill="#CCCCCC", font=sub_font)

    return img


def _create_text_card(
    text: str, width: int, height: int, bg_color: str
) -> Image.Image:
    img = Image.new("RGB", (width, height), bg_color)
    draw = ImageDraw.Draw(img)
    font = _get_font(28)

    # Word wrap
    import textwrap
    lines = textwrap.wrap(text, width=50)
    line_height = 36
    total_h = len(lines) * line_height
    y = (height - total_h) // 2

    text_color = "#333333" if bg_color.upper() in ("#FFFFFF", "#FFF", "#F5F5F5") else "#FFFFFF"
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        tw = bbox[2] - bbox[0]
        draw.text(((width - tw) // 2, y), line, fill=text_color, font=font)
        y += line_height

    return img
