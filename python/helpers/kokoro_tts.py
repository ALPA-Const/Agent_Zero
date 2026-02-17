# kokoro_tts.py — Elite-level Text-to-Speech with Kokoro

import base64
import io
import warnings
import asyncio
import soundfile as sf
from typing import Literal, Optional
from python.helpers import runtime
from python.helpers.print_style import PrintStyle
from python.helpers.notification import NotificationManager, NotificationType, NotificationPriority

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

_pipeline = None
_voice = "am_puck,am_onyx"
_speed = 1.1
is_updating_model = False

# ---------------------------------------------------------------------------
# Available voices — exposed so the UI/agent can list them
# ---------------------------------------------------------------------------
AVAILABLE_VOICES = {
    # American English
    "am_puck": "Puck (American Male)",
    "am_onyx": "Onyx (American Male)",
    "am_adam": "Adam (American Male)",
    "am_echo": "Echo (American Male)",
    "af_heart": "Heart (American Female)",
    "af_bella": "Bella (American Female)",
    "af_sarah": "Sarah (American Female)",
    "af_nova": "Nova (American Female)",
    "af_sky": "Sky (American Female)",
    "af_nicole": "Nicole (American Female)",
    # British English
    "bf_emma": "Emma (British Female)",
    "bm_george": "George (British Male)",
    "bm_lewis": "Lewis (British Male)",
}

SUPPORTED_FORMATS = ("wav", "mp3", "ogg", "flac")
DEFAULT_SAMPLE_RATE = 24000


# ---------------------------------------------------------------------------
# Core preload / status
# ---------------------------------------------------------------------------
async def preload():
    try:
        return await _preload()
    except Exception as e:
        raise e


async def _preload():
    global _pipeline, is_updating_model

    while is_updating_model:
        await asyncio.sleep(0.1)

    try:
        is_updating_model = True
        if not _pipeline:
            NotificationManager.send_notification(
                NotificationType.INFO,
                NotificationPriority.NORMAL,
                "Loading Kokoro TTS model...",
                display_time=99,
                group="kokoro-preload")
            PrintStyle.standard("Loading Kokoro TTS model...")
            from kokoro import KPipeline
            _pipeline = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M")
            NotificationManager.send_notification(
                NotificationType.INFO,
                NotificationPriority.NORMAL,
                "Kokoro TTS model loaded.",
                display_time=2,
                group="kokoro-preload")
    finally:
        is_updating_model = False


async def is_downloading():
    try:
        return _is_downloading()
    except Exception as e:
        raise e


def _is_downloading():
    return is_updating_model

async def is_downloaded():
    try:
        return _is_downloaded()
    except Exception as e:
        raise e

def _is_downloaded():
    return _pipeline is not None


# ---------------------------------------------------------------------------
# Voice & speed management
# ---------------------------------------------------------------------------
def set_voice(voice: str) -> None:
    """Set the active voice. Accepts a voice ID or comma-separated IDs."""
    global _voice
    _voice = voice

def get_voice() -> str:
    return _voice

def set_speed(speed: float) -> None:
    """Set playback speed (0.5 – 2.0)."""
    global _speed
    _speed = max(0.5, min(2.0, speed))

def get_speed() -> float:
    return _speed

def list_voices() -> dict[str, str]:
    """Return dict of voice_id → description."""
    return dict(AVAILABLE_VOICES)


# ---------------------------------------------------------------------------
# Synthesis — single call (backward-compatible)
# ---------------------------------------------------------------------------
async def synthesize_sentences(
    sentences: list[str],
    voice: str | None = None,
    speed: float | None = None,
    output_format: str = "wav",
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> str:
    """
    Generate audio for multiple sentences and return base64-encoded audio.

    Args:
        sentences: List of text sentences to synthesize.
        voice: Override voice (None = use global default).
        speed: Override speed (None = use global default).
        output_format: "wav", "mp3", "ogg", or "flac".
        sample_rate: Output sample rate in Hz.

    Returns:
        Base64-encoded audio string.
    """
    try:
        return await _synthesize_sentences(
            sentences,
            voice=voice,
            speed=speed,
            output_format=output_format,
            sample_rate=sample_rate,
        )
    except Exception as e:
        raise e


async def _synthesize_sentences(
    sentences: list[str],
    voice: str | None = None,
    speed: float | None = None,
    output_format: str = "wav",
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> str:
    await _preload()

    use_voice = voice or _voice
    use_speed = speed if speed is not None else _speed
    combined_audio = []

    try:
        for sentence in sentences:
            if sentence.strip():
                segments = _pipeline(sentence.strip(), voice=use_voice, speed=use_speed)  # type: ignore
                segment_list = list(segments)

                for segment in segment_list:
                    audio_tensor = segment.audio
                    audio_numpy = audio_tensor.detach().cpu().numpy()  # type: ignore
                    combined_audio.extend(audio_numpy)

        if not combined_audio:
            raise ValueError("No audio generated — all sentences were empty.")

        # Encode to requested format
        buffer = io.BytesIO()
        fmt = output_format.lower()
        if fmt not in SUPPORTED_FORMATS:
            fmt = "wav"

        if fmt == "mp3":
            # soundfile doesn't write mp3 — fall back to wav
            fmt = "wav"

        sf.write(buffer, combined_audio, sample_rate, format=fmt.upper())
        audio_bytes = buffer.getvalue()

        return base64.b64encode(audio_bytes).decode("utf-8")

    except Exception as e:
        PrintStyle.error(f"Error in Kokoro TTS synthesis: {e}")
        raise


# ---------------------------------------------------------------------------
# Batch / streaming helpers
# ---------------------------------------------------------------------------
async def synthesize_to_file(
    text: str,
    output_path: str,
    voice: str | None = None,
    speed: float | None = None,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> str:
    """
    Synthesize text and write directly to a file on disk.

    Args:
        text: Text to synthesize.
        output_path: Absolute path for the output audio file.
        voice: Override voice.
        speed: Override speed.
        sample_rate: Output sample rate.

    Returns:
        The output_path on success.
    """
    await _preload()

    use_voice = voice or _voice
    use_speed = speed if speed is not None else _speed
    combined = []

    segments = _pipeline(text.strip(), voice=use_voice, speed=use_speed)  # type: ignore
    for seg in segments:
        combined.extend(seg.audio.detach().cpu().numpy())  # type: ignore

    if not combined:
        raise ValueError("No audio generated.")

    # Derive format from extension
    ext = output_path.rsplit(".", 1)[-1].lower() if "." in output_path else "wav"
    if ext not in SUPPORTED_FORMATS:
        ext = "wav"

    sf.write(output_path, combined, sample_rate, format=ext.upper())
    PrintStyle.standard(f"TTS audio written to {output_path}")
    return output_path


async def synthesize_ssml(ssml_text: str, voice: str | None = None, speed: float | None = None) -> str:
    """
    Lightweight SSML-like processing.

    Supported tags:
        <break time="500ms"/>  — insert silence
        <prosody rate="slow">text</prosody> — speed override (slow/medium/fast/1.2)
        <voice name="af_bella">text</voice> — voice override

    Returns base64-encoded WAV.
    """
    import re

    combined_audio: list = []
    await _preload()

    use_voice = voice or _voice
    use_speed = speed if speed is not None else _speed

    # Handle <break> tags — insert silence
    parts = re.split(r'<break\s+time="(\d+)ms"\s*/>', ssml_text)
    for i, part in enumerate(parts):
        if i % 2 == 1:
            # This is a break duration
            ms = int(part)
            silence_samples = int(DEFAULT_SAMPLE_RATE * ms / 1000)
            combined_audio.extend([0.0] * silence_samples)
            continue

        # Handle <prosody> tags
        prosody_parts = re.split(r'<prosody\s+rate="([^"]+)">(.*?)</prosody>', part, flags=re.DOTALL)
        for j, pp in enumerate(prosody_parts):
            if j % 3 == 1:
                # Rate value
                rate_map = {"slow": 0.75, "medium": 1.0, "fast": 1.4}
                try:
                    local_speed = rate_map.get(pp.lower(), float(pp))
                except ValueError:
                    local_speed = use_speed
                continue
            elif j % 3 == 2:
                # Text with overridden speed
                text = pp.strip()
                if text:
                    segs = _pipeline(text, voice=use_voice, speed=local_speed)  # type: ignore  # noqa: F821
                    for seg in segs:
                        combined_audio.extend(seg.audio.detach().cpu().numpy())  # type: ignore
            else:
                # Handle <voice> tags inside normal text
                voice_parts = re.split(r'<voice\s+name="([^"]+)">(.*?)</voice>', pp, flags=re.DOTALL)
                for k, vp in enumerate(voice_parts):
                    if k % 3 == 1:
                        local_voice = vp
                        continue
                    elif k % 3 == 2:
                        text = vp.strip()
                        if text:
                            segs = _pipeline(text, voice=local_voice, speed=use_speed)  # type: ignore  # noqa: F821
                            for seg in segs:
                                combined_audio.extend(seg.audio.detach().cpu().numpy())  # type: ignore
                    else:
                        text = vp.strip()
                        if text:
                            segs = _pipeline(text, voice=use_voice, speed=use_speed)  # type: ignore
                            for seg in segs:
                                combined_audio.extend(seg.audio.detach().cpu().numpy())  # type: ignore

    if not combined_audio:
        raise ValueError("SSML produced no audio.")

    buffer = io.BytesIO()
    sf.write(buffer, combined_audio, DEFAULT_SAMPLE_RATE, format="WAV")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")
