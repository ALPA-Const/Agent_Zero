# whisper.py — Elite-level Speech-to-Text with OpenAI Whisper

import base64
import os
import warnings
import whisper
import tempfile
import asyncio
from typing import Any, Optional
from python.helpers import runtime, rfc, settings, files
from python.helpers.print_style import PrintStyle
from python.helpers.notification import NotificationManager, NotificationType, NotificationPriority

# Suppress FutureWarning from torch.load
warnings.filterwarnings("ignore", category=FutureWarning)

_model = None
_model_name = ""
is_updating_model = False  # Tracks whether the model is currently updating

AVAILABLE_MODELS = ["tiny", "base", "small", "medium", "large", "turbo"]


# ---------------------------------------------------------------------------
# Preload / status
# ---------------------------------------------------------------------------
async def preload(model_name: str):
    try:
        return await _preload(model_name)
    except Exception as e:
        raise e

async def _preload(model_name: str):
    global _model, _model_name, is_updating_model

    while is_updating_model:
        await asyncio.sleep(0.1)

    try:
        is_updating_model = True
        if not _model or _model_name != model_name:
            NotificationManager.send_notification(
                NotificationType.INFO,
                NotificationPriority.NORMAL,
                "Loading Whisper model...",
                display_time=99,
                group="whisper-preload")
            PrintStyle.standard(f"Loading Whisper model: {model_name}")
            _model = whisper.load_model(name=model_name, download_root=files.get_abs_path("/tmp/models/whisper"))  # type: ignore
            _model_name = model_name
            NotificationManager.send_notification(
                NotificationType.INFO,
                NotificationPriority.NORMAL,
                "Whisper model loaded.",
                display_time=2,
                group="whisper-preload")
    finally:
        is_updating_model = False

async def is_downloading():
    return _is_downloading()

def _is_downloading():
    return is_updating_model

async def is_downloaded():
    try:
        return _is_downloaded()
    except Exception as e:
        raise e

def _is_downloaded():
    return _model is not None


# ---------------------------------------------------------------------------
# Core transcription — base64 audio (backward-compatible)
# ---------------------------------------------------------------------------
async def transcribe(model_name: str, audio_bytes_b64: str, **kwargs) -> dict:
    """
    Transcribe base64-encoded audio.

    Args:
        model_name: Whisper model size.
        audio_bytes_b64: Base64-encoded audio bytes (WAV, MP3, etc.).
        **kwargs: Extra arguments forwarded to whisper.transcribe():
            - language: Force source language (e.g., "en", "fr")
            - task: "transcribe" (default) or "translate" (→ English)
            - word_timestamps: bool — include word-level timestamps
            - initial_prompt: str — prompt/context for the decoder

    Returns:
        Whisper result dict with keys: text, segments, language, etc.
    """
    return await _transcribe(model_name, audio_bytes_b64, **kwargs)


async def _transcribe(model_name: str, audio_bytes_b64: str, **kwargs) -> dict:
    await _preload(model_name)

    # Decode audio bytes if encoded as a base64 string
    audio_bytes = base64.b64decode(audio_bytes_b64)

    # Create temp audio file
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as audio_file:
        audio_file.write(audio_bytes)
        temp_path = audio_file.name
    try:
        # Build transcribe options
        opts: dict[str, Any] = {"fp16": False}
        if kwargs.get("language"):
            opts["language"] = kwargs["language"]
        if kwargs.get("task"):
            opts["task"] = kwargs["task"]
        if kwargs.get("word_timestamps"):
            opts["word_timestamps"] = True
        if kwargs.get("initial_prompt"):
            opts["initial_prompt"] = kwargs["initial_prompt"]

        result = _model.transcribe(temp_path, **opts)  # type: ignore
        return result
    finally:
        try:
            os.remove(temp_path)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# File-based transcription — accepts a file path on disk
# ---------------------------------------------------------------------------
async def transcribe_file(
    model_name: str,
    file_path: str,
    language: str | None = None,
    task: str = "transcribe",
    word_timestamps: bool = False,
    initial_prompt: str = "",
) -> dict:
    """
    Transcribe an audio file from disk.

    Args:
        model_name: Whisper model size.
        file_path: Absolute path to audio file (WAV, MP3, FLAC, OGG, etc.).
        language: Force source language code (None = auto-detect).
        task: "transcribe" or "translate" (translates to English).
        word_timestamps: Include word-level timing.
        initial_prompt: Optional prompt/context for decoder.

    Returns:
        Whisper result dict.
    """
    await _preload(model_name)

    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"Audio file not found: {file_path}")

    opts: dict[str, Any] = {"fp16": False}
    if language:
        opts["language"] = language
    if task:
        opts["task"] = task
    if word_timestamps:
        opts["word_timestamps"] = True
    if initial_prompt:
        opts["initial_prompt"] = initial_prompt

    result = _model.transcribe(file_path, **opts)  # type: ignore
    return result


# ---------------------------------------------------------------------------
# Language detection
# ---------------------------------------------------------------------------
async def detect_language(model_name: str, audio_bytes_b64: str) -> dict:
    """
    Detect the spoken language from audio without full transcription.

    Returns:
        Dict with keys:
            - language: ISO language code (e.g., "en")
            - language_probability: confidence score
            - all_probabilities: dict of language → probability
    """
    await _preload(model_name)

    audio_bytes = base64.b64decode(audio_bytes_b64)

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        f.write(audio_bytes)
        temp_path = f.name

    try:
        audio = whisper.load_audio(temp_path)
        audio = whisper.pad_or_trim(audio)
        mel = whisper.log_mel_spectrogram(audio).to(_model.device)  # type: ignore

        _, probs = _model.detect_language(mel)  # type: ignore
        detected = max(probs, key=probs.get)  # type: ignore

        return {
            "language": detected,
            "language_probability": probs[detected],
            "all_probabilities": dict(sorted(probs.items(), key=lambda x: -x[1])[:10]),
        }
    finally:
        try:
            os.remove(temp_path)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Batch transcription
# ---------------------------------------------------------------------------
async def transcribe_batch(
    model_name: str,
    file_paths: list[str],
    language: str | None = None,
    task: str = "transcribe",
) -> list[dict]:
    """
    Transcribe multiple audio files.

    Args:
        model_name: Whisper model size.
        file_paths: List of absolute paths to audio files.
        language: Force language (None = auto-detect per file).
        task: "transcribe" or "translate".

    Returns:
        List of Whisper result dicts, one per file.
    """
    await _preload(model_name)

    results = []
    for path in file_paths:
        try:
            result = await transcribe_file(
                model_name, path, language=language, task=task,
            )
            result["source_file"] = path
            results.append(result)
        except Exception as e:
            results.append({
                "source_file": path,
                "error": str(e),
                "text": "",
            })
    return results


# ---------------------------------------------------------------------------
# SRT / VTT subtitle generation
# ---------------------------------------------------------------------------
async def transcribe_to_srt(
    model_name: str,
    file_path: str,
    language: str | None = None,
    output_path: str | None = None,
) -> str:
    """
    Transcribe audio and return SRT-formatted subtitles.

    Args:
        model_name: Whisper model size.
        file_path: Path to audio file.
        language: Force language.
        output_path: If provided, writes SRT to this file and returns the path.

    Returns:
        SRT subtitle string (or output_path if file was written).
    """
    result = await transcribe_file(model_name, file_path, language=language)
    segments = result.get("segments", [])

    srt_lines = []
    for i, seg in enumerate(segments, 1):
        start = _format_timestamp_srt(seg["start"])
        end = _format_timestamp_srt(seg["end"])
        text = seg["text"].strip()
        srt_lines.append(f"{i}\n{start} --> {end}\n{text}\n")

    srt_content = "\n".join(srt_lines)

    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(srt_content)
        PrintStyle.standard(f"SRT subtitles written to {output_path}")
        return output_path

    return srt_content


async def transcribe_to_vtt(
    model_name: str,
    file_path: str,
    language: str | None = None,
    output_path: str | None = None,
) -> str:
    """
    Transcribe audio and return WebVTT-formatted subtitles.

    Returns:
        VTT subtitle string (or output_path if file was written).
    """
    result = await transcribe_file(model_name, file_path, language=language)
    segments = result.get("segments", [])

    vtt_lines = ["WEBVTT\n"]
    for seg in segments:
        start = _format_timestamp_vtt(seg["start"])
        end = _format_timestamp_vtt(seg["end"])
        text = seg["text"].strip()
        vtt_lines.append(f"{start} --> {end}\n{text}\n")

    vtt_content = "\n".join(vtt_lines)

    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(vtt_content)
        PrintStyle.standard(f"VTT subtitles written to {output_path}")
        return output_path

    return vtt_content


def _format_timestamp_srt(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds % 1) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _format_timestamp_vtt(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds % 1) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"
