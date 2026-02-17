"""Tests for python/helpers/music_generator.py"""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from python.helpers import music_generator as mg


# ---------------------------------------------------------------------------
# Tone generation
# ---------------------------------------------------------------------------
class TestToneGeneration:
    def test_sine_tone(self):
        tone = mg.generate_tone(440, 0.5, "sine")
        assert isinstance(tone, np.ndarray)
        assert len(tone) == int(mg.DEFAULT_SAMPLE_RATE * 0.5)
        assert np.max(np.abs(tone)) <= 0.5 + 0.01

    def test_square_wave(self):
        tone = mg.generate_tone(440, 0.1, "square", amplitude=0.3)
        assert len(tone) > 0
        unique_vals = np.unique(np.round(tone, 5))
        assert len(unique_vals) <= 3  # -0.3, 0, 0.3

    def test_sawtooth_wave(self):
        tone = mg.generate_tone(440, 0.1, "sawtooth")
        assert len(tone) > 0

    def test_triangle_wave(self):
        tone = mg.generate_tone(440, 0.1, "triangle")
        assert len(tone) > 0

    def test_custom_sample_rate(self):
        tone = mg.generate_tone(440, 1.0, sample_rate=22050)
        assert len(tone) == 22050


class TestNoiseGeneration:
    def test_white_noise(self):
        noise = mg.generate_noise(0.5, "white", 0.3)
        assert len(noise) == int(mg.DEFAULT_SAMPLE_RATE * 0.5)
        assert np.max(np.abs(noise)) <= 1.0


# ---------------------------------------------------------------------------
# Note / Chord / Scale
# ---------------------------------------------------------------------------
class TestNoteGeneration:
    def test_note_a4(self):
        note = mg.generate_note("A", 4, 0.5)
        assert len(note) > 0

    def test_note_c_sharp(self):
        note = mg.generate_note("C#", 5, 0.3)
        assert len(note) > 0

    def test_note_flat(self):
        note = mg.generate_note("Bb", 3, 0.3)
        assert len(note) > 0

    def test_invalid_note_raises(self):
        with pytest.raises(ValueError, match="Unknown note"):
            mg.generate_note("X", 4, 0.3)


class TestChordGeneration:
    def test_major_chord(self):
        chord = mg.generate_chord("C", 4, "major", 1.0)
        assert len(chord) == mg.DEFAULT_SAMPLE_RATE

    def test_minor_chord(self):
        chord = mg.generate_chord("A", 3, "minor", 0.5)
        assert len(chord) > 0

    def test_seventh_chord(self):
        chord = mg.generate_chord("G", 4, "dom7", 0.5)
        assert len(chord) > 0


class TestScaleGeneration:
    def test_major_scale(self):
        scale = mg.generate_scale("C", 4, "major", 0.2)
        expected_notes = 7
        expected_len = int(mg.DEFAULT_SAMPLE_RATE * 0.2 * expected_notes)
        assert len(scale) == expected_len

    def test_pentatonic(self):
        scale = mg.generate_scale("A", 4, "pentatonic_minor", 0.1)
        assert len(scale) > 0

    def test_descending_scale(self):
        asc = mg.generate_scale("C", 4, "major", 0.1, ascending=True)
        desc = mg.generate_scale("C", 4, "major", 0.1, ascending=False)
        assert len(asc) == len(desc)


# ---------------------------------------------------------------------------
# Melody
# ---------------------------------------------------------------------------
class TestMelody:
    def test_simple_melody(self):
        notes = [
            {"note": "C", "octave": 4, "beats": 1},
            {"note": "E", "octave": 4, "beats": 1},
            {"note": "G", "octave": 4, "beats": 1},
            {"rest": True, "beats": 0.5},
            {"note": "C", "octave": 5, "beats": 2},
        ]
        melody = mg.generate_melody(notes, bpm=120)
        assert len(melody) > 0

    def test_empty_melody(self):
        melody = mg.generate_melody([], bpm=120)
        assert len(melody) == 0


# ---------------------------------------------------------------------------
# Drum patterns
# ---------------------------------------------------------------------------
class TestDrumPattern:
    def test_basic_pattern(self):
        drums = mg.generate_drum_pattern("x-o-x-o-", bpm=120)
        assert len(drums) > 0

    def test_complex_pattern(self):
        drums = mg.generate_drum_pattern("x-hox-ho", bpm=140, steps_per_beat=4)
        assert len(drums) > 0

    def test_empty_pattern(self):
        drums = mg.generate_drum_pattern("", bpm=120)
        assert len(drums) == 0


# ---------------------------------------------------------------------------
# Effects
# ---------------------------------------------------------------------------
class TestEffects:
    def test_fade(self):
        tone = mg.generate_tone(440, 1.0)
        faded = mg.apply_fade(tone, fade_in=0.1, fade_out=0.1)
        assert len(faded) == len(tone)
        assert abs(faded[0]) < 0.01  # should start near zero

    def test_echo(self):
        tone = mg.generate_tone(440, 0.5)
        echoed = mg.apply_echo(tone, delay=0.2, decay=0.5, repeats=2)
        assert len(echoed) > len(tone)

    def test_reverb(self):
        tone = mg.generate_tone(440, 0.5)
        reverbed = mg.apply_reverb(tone, room_size=0.5)
        assert len(reverbed) == len(tone)


# ---------------------------------------------------------------------------
# Multi-track mixing
# ---------------------------------------------------------------------------
class TestMixTracks:
    def test_mix_two_tracks(self):
        t1 = mg.generate_tone(440, 1.0)
        t2 = mg.generate_tone(660, 1.0)
        mixed = mg.mix_tracks([
            {"audio": t1, "volume": 0.5, "pan": -0.5},
            {"audio": t2, "volume": 0.5, "pan": 0.5},
        ])
        assert mixed.shape == (len(t1), 2)

    def test_mix_with_offset(self):
        t1 = mg.generate_tone(440, 0.5)
        t2 = mg.generate_tone(660, 0.5)
        mixed = mg.mix_tracks([
            {"audio": t1, "volume": 1.0, "pan": 0.0, "offset": 0.0},
            {"audio": t2, "volume": 1.0, "pan": 0.0, "offset": 0.5},
        ])
        expected_len = int(mg.DEFAULT_SAMPLE_RATE * 1.0)
        assert mixed.shape[0] == expected_len


# ---------------------------------------------------------------------------
# Presets
# ---------------------------------------------------------------------------
class TestPresets:
    def test_ambient_pad(self):
        pad = mg.generate_ambient_pad("C", 3, 2.0)
        assert len(pad) == int(mg.DEFAULT_SAMPLE_RATE * 2.0)

    def test_arpeggio(self):
        arp = mg.generate_arpeggio("C", 4, "major", bpm=140, bars=1)
        assert len(arp) > 0


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------
class TestExport:
    def test_save_wav(self, tmp_path):
        tone = mg.generate_tone(440, 0.5)
        out = str(tmp_path / "test.wav")
        result = mg.save_audio(tone, out)
        assert result == out
        assert os.path.isfile(out)
        assert os.path.getsize(out) > 0

    def test_to_base64(self):
        tone = mg.generate_tone(440, 0.1)
        b64 = mg.audio_to_base64(tone)
        assert len(b64) > 0
        import base64
        decoded = base64.b64decode(b64)
        assert decoded[:4] == b"RIFF"  # WAV header
