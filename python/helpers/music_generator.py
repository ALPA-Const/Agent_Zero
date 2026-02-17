# music_generator.py — Programmatic Music & Audio Generation
#
# Generates music, sound effects, tones, and audio compositions
# using pure Python (numpy + soundfile). No external API calls needed.
#
# Capabilities:
# - Tone generation (sine, square, sawtooth, triangle)
# - Chord and scale generation
# - Melody composition from note sequences
# - Drum pattern / beat generation
# - Audio effects (reverb, fade, echo)
# - Multi-track mixing
# - Export to WAV/FLAC/OGG

import base64
import io
import math
import os
from typing import Any

import numpy as np

try:
    import soundfile as sf
except ImportError:
    sf = None  # type: ignore[assignment]

from python.helpers.print_style import PrintStyle


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_SAMPLE_RATE = 44100
DEFAULT_BPM = 120

# Note frequencies (A4 = 440 Hz, 12-TET tuning)
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def _note_freq(note: str, octave: int = 4) -> float:
    """Convert note name + octave to frequency in Hz."""
    note = note.upper().strip()
    flat_map = {"DB": "C#", "EB": "D#", "FB": "E", "GB": "F#", "AB": "G#", "BB": "A#", "CB": "B"}
    if note in flat_map:
        note = flat_map[note]
    if note not in NOTE_NAMES:
        raise ValueError(f"Unknown note: {note}")
    semitones = NOTE_NAMES.index(note) - NOTE_NAMES.index("A") + (octave - 4) * 12
    return 440.0 * (2.0 ** (semitones / 12.0))


# Common chord patterns (semitone intervals from root)
CHORD_PATTERNS: dict[str, list[int]] = {
    "major": [0, 4, 7],
    "minor": [0, 3, 7],
    "dim": [0, 3, 6],
    "aug": [0, 4, 8],
    "maj7": [0, 4, 7, 11],
    "min7": [0, 3, 7, 10],
    "dom7": [0, 4, 7, 10],
    "sus2": [0, 2, 7],
    "sus4": [0, 5, 7],
    "power": [0, 7],
}

# Scale patterns (semitone intervals)
SCALE_PATTERNS: dict[str, list[int]] = {
    "major": [0, 2, 4, 5, 7, 9, 11],
    "minor": [0, 2, 3, 5, 7, 8, 10],
    "pentatonic_major": [0, 2, 4, 7, 9],
    "pentatonic_minor": [0, 3, 5, 7, 10],
    "blues": [0, 3, 5, 6, 7, 10],
    "chromatic": list(range(12)),
    "dorian": [0, 2, 3, 5, 7, 9, 10],
    "mixolydian": [0, 2, 4, 5, 7, 9, 10],
    "harmonic_minor": [0, 2, 3, 5, 7, 8, 11],
}


# ---------------------------------------------------------------------------
# 1. Waveform generators
# ---------------------------------------------------------------------------
def generate_tone(
    frequency: float = 440.0,
    duration: float = 1.0,
    waveform: str = "sine",
    amplitude: float = 0.5,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> np.ndarray:
    """
    Generate a single tone waveform.

    waveform: "sine", "square", "sawtooth", "triangle"
    Returns: numpy array of samples (float64, -1.0 to 1.0)
    """
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)

    if waveform == "sine":
        wave = np.sin(2 * np.pi * frequency * t)
    elif waveform == "square":
        wave = np.sign(np.sin(2 * np.pi * frequency * t))
    elif waveform == "sawtooth":
        wave = 2 * (frequency * t % 1) - 1
    elif waveform == "triangle":
        wave = 2 * np.abs(2 * (frequency * t % 1) - 1) - 1
    else:
        wave = np.sin(2 * np.pi * frequency * t)

    return (wave * amplitude).astype(np.float64)


def generate_noise(
    duration: float = 1.0,
    noise_type: str = "white",
    amplitude: float = 0.3,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> np.ndarray:
    """Generate noise. noise_type: 'white' or 'pink'."""
    n_samples = int(sample_rate * duration)

    if noise_type == "pink":
        white = np.random.randn(n_samples)
        b = [0.049922035, -0.095993537, 0.050612699, -0.004709510]
        a = [1, -2.494956002, 2.017265875, -0.522189400]
        try:
            from scipy.signal import lfilter  # type: ignore[import-untyped]
            pink = lfilter(b, a, white)
        except ImportError:
            pink = white
        pink = pink / (np.max(np.abs(pink)) or 1)
        return (pink * amplitude).astype(np.float64)
    else:
        white = np.random.randn(n_samples)
        white = white / (np.max(np.abs(white)) or 1)
        return (white * amplitude).astype(np.float64)


# ---------------------------------------------------------------------------
# 2. Note / Chord / Scale generation
# ---------------------------------------------------------------------------
def generate_note(
    note: str,
    octave: int = 4,
    duration: float = 0.5,
    waveform: str = "sine",
    amplitude: float = 0.5,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> np.ndarray:
    """Generate a single musical note."""
    freq = _note_freq(note, octave)
    tone = generate_tone(freq, duration, waveform, amplitude, sample_rate)
    return _apply_envelope(tone, sample_rate, attack=0.01, release=0.05)


def generate_chord(
    root: str,
    octave: int = 4,
    chord_type: str = "major",
    duration: float = 1.0,
    waveform: str = "sine",
    amplitude: float = 0.4,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> np.ndarray:
    """Generate a chord by stacking notes."""
    pattern = CHORD_PATTERNS.get(chord_type, CHORD_PATTERNS["major"])
    root_freq = _note_freq(root, octave)

    chord = np.zeros(int(sample_rate * duration))
    for semitone_offset in pattern:
        freq = root_freq * (2.0 ** (semitone_offset / 12.0))
        tone = generate_tone(freq, duration, waveform, amplitude / len(pattern), sample_rate)
        chord[:len(tone)] += tone

    return _apply_envelope(chord, sample_rate, attack=0.02, release=0.1)


def generate_scale(
    root: str,
    octave: int = 4,
    scale_type: str = "major",
    note_duration: float = 0.3,
    waveform: str = "sine",
    amplitude: float = 0.5,
    ascending: bool = True,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> np.ndarray:
    """Generate an ascending or descending scale."""
    pattern = SCALE_PATTERNS.get(scale_type, SCALE_PATTERNS["major"])
    root_freq = _note_freq(root, octave)

    intervals = list(pattern)
    if not ascending:
        intervals = list(reversed(intervals))

    parts = []
    for semitone_offset in intervals:
        freq = root_freq * (2.0 ** (semitone_offset / 12.0))
        tone = generate_tone(freq, note_duration, waveform, amplitude, sample_rate)
        tone = _apply_envelope(tone, sample_rate, attack=0.01, release=0.03)
        parts.append(tone)

    return np.concatenate(parts)


# ---------------------------------------------------------------------------
# 3. Melody from note sequence
# ---------------------------------------------------------------------------
def generate_melody(
    notes: list[dict[str, Any]],
    bpm: int = DEFAULT_BPM,
    waveform: str = "sine",
    amplitude: float = 0.5,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> np.ndarray:
    """
    Generate a melody from a sequence of notes.

    notes: list of dicts:
        {"note": "C", "octave": 4, "beats": 1}    — play a note
        {"rest": True, "beats": 0.5}                — silence
    bpm: beats per minute
    """
    beat_duration = 60.0 / bpm
    parts = []

    for item in notes:
        beats = item.get("beats", 1)
        duration = beats * beat_duration

        if item.get("rest"):
            parts.append(np.zeros(int(sample_rate * duration)))
        else:
            note_name = item.get("note", "C")
            octave = item.get("octave", 4)
            freq = _note_freq(note_name, octave)
            tone = generate_tone(freq, duration, waveform, amplitude, sample_rate)
            tone = _apply_envelope(tone, sample_rate, attack=0.01, release=min(0.05, duration * 0.2))
            parts.append(tone)

    return np.concatenate(parts) if parts else np.array([], dtype=np.float64)


# ---------------------------------------------------------------------------
# 4. Drum / Beat patterns
# ---------------------------------------------------------------------------
def generate_drum_pattern(
    pattern: str = "x-o-x-o-",
    bpm: int = DEFAULT_BPM,
    steps_per_beat: int = 2,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> np.ndarray:
    """
    Generate a drum pattern from a string.

    Characters:
        x = kick (low tone)
        o = snare (noise burst)
        h = hi-hat (high short noise)
        - = silence

    pattern: e.g., "x--x--o-" for a basic rock beat
    bpm: tempo
    steps_per_beat: subdivisions per beat
    """
    step_duration = 60.0 / bpm / steps_per_beat
    parts = []

    for char in pattern.lower():
        n_samples = int(sample_rate * step_duration)

        if char == "x":  # Kick
            t = np.linspace(0, step_duration, n_samples, endpoint=False)
            freq_sweep = 150 * np.exp(-8 * t)
            kick = np.sin(2 * np.pi * freq_sweep * t) * np.exp(-6 * t) * 0.8
            parts.append(kick)
        elif char == "o":  # Snare
            noise = np.random.randn(n_samples) * 0.4
            tone = np.sin(2 * np.pi * 200 * np.linspace(0, step_duration, n_samples)) * 0.3
            env = np.exp(-10 * np.linspace(0, step_duration, n_samples))
            snare = (noise + tone) * env
            parts.append(snare)
        elif char == "h":  # Hi-hat
            noise = np.random.randn(n_samples) * 0.2
            env = np.exp(-30 * np.linspace(0, step_duration, n_samples))
            hihat = noise * env
            parts.append(hihat)
        else:  # Silence
            parts.append(np.zeros(n_samples))

    return np.concatenate(parts) if parts else np.array([], dtype=np.float64)


# ---------------------------------------------------------------------------
# 5. Audio effects
# ---------------------------------------------------------------------------
def apply_fade(
    audio: np.ndarray,
    fade_in: float = 0.0,
    fade_out: float = 0.0,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> np.ndarray:
    """Apply fade in/out to audio."""
    result = audio.copy()
    if fade_in > 0:
        n = int(sample_rate * fade_in)
        result[:n] *= np.linspace(0, 1, n)
    if fade_out > 0:
        n = int(sample_rate * fade_out)
        result[-n:] *= np.linspace(1, 0, n)
    return result


def apply_echo(
    audio: np.ndarray,
    delay: float = 0.3,
    decay: float = 0.5,
    repeats: int = 3,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> np.ndarray:
    """Apply echo/delay effect."""
    delay_samples = int(sample_rate * delay)
    total_len = len(audio) + delay_samples * repeats
    result = np.zeros(total_len)
    result[:len(audio)] = audio

    for i in range(1, repeats + 1):
        offset = delay_samples * i
        amplitude = decay ** i
        end = min(offset + len(audio), total_len)
        result[offset:end] += audio[:end - offset] * amplitude

    peak = np.max(np.abs(result))
    if peak > 1.0:
        result = result / peak
    return result


def apply_reverb(
    audio: np.ndarray,
    room_size: float = 0.5,
    damping: float = 0.5,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> np.ndarray:
    """Simple reverb simulation using multiple delays."""
    delays = [0.029, 0.037, 0.043, 0.053]
    result = audio.copy().astype(np.float64)

    for d in delays:
        delay_samples = int(sample_rate * d * room_size * 2)
        if delay_samples > 0 and delay_samples < len(audio):
            delayed = np.zeros_like(audio)
            delayed[delay_samples:] = audio[:-delay_samples] * (1 - damping) * 0.3
            result += delayed

    peak = np.max(np.abs(result))
    if peak > 1.0:
        result = result / peak
    return result


# ---------------------------------------------------------------------------
# 6. Multi-track mixing
# ---------------------------------------------------------------------------
def mix_tracks(
    tracks: list[dict[str, Any]],
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> np.ndarray:
    """
    Mix multiple audio tracks together.

    tracks: list of {"audio": np.ndarray, "volume": float (0-1), "pan": float (-1 to 1), "offset": float (seconds)}
    Returns: stereo numpy array (n_samples, 2)
    """
    max_len = 0
    for t in tracks:
        offset_samples = int(t.get("offset", 0) * sample_rate)
        max_len = max(max_len, offset_samples + len(t["audio"]))

    mixed = np.zeros((max_len, 2))

    for t in tracks:
        audio = t["audio"]
        volume = t.get("volume", 1.0)
        pan = t.get("pan", 0.0)
        offset = int(t.get("offset", 0) * sample_rate)

        left_gain = volume * min(1.0, 1.0 - pan)
        right_gain = volume * min(1.0, 1.0 + pan)

        end = offset + len(audio)
        mixed[offset:end, 0] += audio * left_gain
        mixed[offset:end, 1] += audio * right_gain

    peak = np.max(np.abs(mixed))
    if peak > 1.0:
        mixed = mixed / peak

    return mixed


# ---------------------------------------------------------------------------
# 7. Composition presets
# ---------------------------------------------------------------------------
def generate_ambient_pad(
    root: str = "C",
    octave: int = 3,
    duration: float = 10.0,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> np.ndarray:
    """Generate a lush ambient pad sound."""
    root_freq = _note_freq(root, octave)
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)

    wave = np.zeros_like(t)
    for detune in [-5, -2, 0, 2, 5]:
        freq = root_freq * (2.0 ** (detune / 1200.0))
        wave += np.sin(2 * np.pi * freq * t) * 0.15

    fifth_freq = root_freq * 1.5
    wave += np.sin(2 * np.pi * fifth_freq * t) * 0.1

    lfo = 0.5 + 0.5 * np.sin(2 * np.pi * 0.1 * t)
    wave *= lfo

    wave = apply_fade(wave, fade_in=2.0, fade_out=3.0, sample_rate=sample_rate)
    return wave


def generate_arpeggio(
    root: str = "C",
    octave: int = 4,
    chord_type: str = "major",
    bpm: int = 140,
    bars: int = 4,
    waveform: str = "triangle",
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> np.ndarray:
    """Generate an arpeggio pattern."""
    pattern = CHORD_PATTERNS.get(chord_type, CHORD_PATTERNS["major"])
    root_freq = _note_freq(root, octave)
    beat_duration = 60.0 / bpm / 4
    total_steps = bars * 16

    parts = []
    for step in range(total_steps):
        idx = step % len(pattern)
        semitone = pattern[idx]
        cycle_pos = step % (len(pattern) * 2)
        if cycle_pos >= len(pattern):
            semitone = pattern[len(pattern) * 2 - 1 - cycle_pos]

        freq = root_freq * (2.0 ** (semitone / 12.0))
        tone = generate_tone(freq, beat_duration * 0.8, waveform, 0.4, sample_rate)
        tone = _apply_envelope(tone, sample_rate, attack=0.005, release=0.02)
        silence = np.zeros(int(sample_rate * beat_duration * 0.2))
        parts.append(np.concatenate([tone, silence]))

    return np.concatenate(parts)


# ---------------------------------------------------------------------------
# 8. Export helpers
# ---------------------------------------------------------------------------
def save_audio(
    audio: np.ndarray,
    path: str,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    format: str | None = None,
) -> str:
    """Save audio to file (WAV, FLAC, OGG). Returns the file path."""
    if sf is None:
        raise ImportError("soundfile is required for audio export. pip install soundfile")

    if format is None:
        ext = path.rsplit(".", 1)[-1].lower() if "." in path else "wav"
        format = {"wav": "WAV", "flac": "FLAC", "ogg": "OGG"}.get(ext, "WAV")

    sf.write(path, audio, sample_rate, format=format)
    PrintStyle.standard(f"Audio saved: {path}")
    return path


def audio_to_base64(
    audio: np.ndarray,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    format: str = "WAV",
) -> str:
    """Encode audio as base64 string for transmission."""
    if sf is None:
        raise ImportError("soundfile is required. pip install soundfile")

    buf = io.BytesIO()
    sf.write(buf, audio, sample_rate, format=format)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------
def _apply_envelope(
    audio: np.ndarray,
    sample_rate: int,
    attack: float = 0.01,
    decay: float = 0.0,
    sustain: float = 1.0,
    release: float = 0.05,
) -> np.ndarray:
    """Apply ADSR envelope to audio."""
    n = len(audio)
    envelope = np.ones(n)

    attack_samples = min(int(sample_rate * attack), n // 2)
    release_samples = min(int(sample_rate * release), n // 2)

    if attack_samples > 0:
        envelope[:attack_samples] = np.linspace(0, 1, attack_samples)
    if release_samples > 0:
        envelope[-release_samples:] = np.linspace(1, 0, release_samples)

    return audio * envelope
