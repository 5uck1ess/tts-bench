"""Tests for VelvetVoice runner reference resolution and safety bounds."""

import json
import subprocess
import sys
import wave
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
RUNNERS_DIR = ROOT / "runners"
if str(RUNNERS_DIR) not in sys.path:
    sys.path.insert(0, str(RUNNERS_DIR))

import velvet_runner  # noqa: E402


def _write_pcm_wav(path: Path, duration_s: float, sample_rate: int = 8000) -> Path:
    n_frames = int(round(duration_s * sample_rate))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(1)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x80" * n_frames)
    return path


def test_default_voice_uses_base_capacity():
    assert velvet_runner._resolve_reference(None) == ("anna", 512)


@pytest.mark.parametrize(
    ("duration_s", "expected_capacity"),
    [
        (15.0, 512),
        (45.0, 1024),
        (67.1, 2048),
        (90.0, 2048),
    ],
)
def test_capacity_tiers(tmp_path, duration_s, expected_capacity):
    wav = _write_pcm_wav(tmp_path / f"ref_{duration_s}.wav", duration_s)
    resolved, capacity = velvet_runner._resolve_reference(str(wav))
    assert resolved == wav.resolve()
    assert capacity == expected_capacity


def test_tilde_reference_matches_absolute_path(tmp_path, monkeypatch):
    wav = _write_pcm_wav(tmp_path / "clip.wav", 67.1)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))

    tilde_res = velvet_runner._resolve_reference("~/clip.wav")
    abs_res = velvet_runner._resolve_reference(str(wav))

    assert tilde_res == abs_res == (wav.resolve(), 2048)


def test_rejects_reference_over_duration_cap(tmp_path):
    wav = _write_pcm_wav(tmp_path / "long.wav", 95.0)
    with pytest.raises(ValueError, match="too long"):
        velvet_runner._resolve_reference(str(wav))


def test_rejects_reference_over_byte_cap(tmp_path, monkeypatch):
    wav = _write_pcm_wav(tmp_path / "oversized.wav", 1.0)
    monkeypatch.setattr(velvet_runner, "MAX_REFERENCE_BYTES", 1024)
    with pytest.raises(ValueError, match="too large"):
        velvet_runner._resolve_reference(str(wav))


def test_rejects_missing_directory_empty_and_corrupt(tmp_path):
    with pytest.raises(FileNotFoundError, match="not found"):
        velvet_runner._resolve_reference(str(tmp_path / "missing.wav"))

    with pytest.raises(ValueError, match="not a regular file"):
        velvet_runner._resolve_reference(str(tmp_path))

    empty = tmp_path / "empty.wav"
    empty.write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        velvet_runner._resolve_reference(str(empty))

    corrupt = tmp_path / "corrupt.wav"
    corrupt.write_bytes(b"not a real wav header")
    with pytest.raises(ValueError, match="Could not read"):
        velvet_runner._resolve_reference(str(corrupt))


def test_cli_rejects_oversized_reference_before_model_load(tmp_path):
    wav = _write_pcm_wav(tmp_path / "too_long.wav", 95.0)
    out = tmp_path / "out.wav"
    proc = subprocess.run(
        [
            sys.executable,
            str(RUNNERS_DIR / "velvet_runner.py"),
            "--text",
            "Hello.",
            "--out",
            str(out),
            "--device",
            "cpu",
            "--reference",
            str(wav),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["ok"] is False
    assert "too long" in payload["error"]
    assert not out.exists()
