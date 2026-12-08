"""Tests for VoXtream3 runner validation, reference bounds, and env setup."""

import json
import os
import subprocess
import sys
import wave
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
RUNNERS_DIR = ROOT / "runners"
if str(RUNNERS_DIR) not in sys.path:
    sys.path.insert(0, str(RUNNERS_DIR))

import voxtream3_runner  # noqa: E402


def _write_pcm_wav(path: Path, duration_s: float, sample_rate: int = 8000) -> Path:
    n_frames = int(round(duration_s * sample_rate))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(1)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x80" * n_frames)
    return path


def _run_cli(*extra_args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(RUNNERS_DIR / "voxtream3_runner.py"), *extra_args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_default_reference_uses_house_ref(tmp_path):
    house = _write_pcm_wav(tmp_path / "chris.wav", 15.0)
    resolved = voxtream3_runner._resolve_reference(None, default_ref=house)
    assert resolved == house.resolve()


def test_tilde_reference_matches_absolute_path(tmp_path, monkeypatch):
    wav = _write_pcm_wav(tmp_path / "clip.wav", 3.5)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))

    tilde_res = voxtream3_runner._resolve_reference("~/clip.wav")
    abs_res = voxtream3_runner._resolve_reference(str(wav))
    assert tilde_res == abs_res == wav.resolve()


def test_rejects_missing_directory_empty_corrupt_short_and_oversized(tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError, match="not found"):
        voxtream3_runner._resolve_reference(str(tmp_path / "missing.wav"))

    with pytest.raises(ValueError, match="not a regular file"):
        voxtream3_runner._resolve_reference(str(tmp_path))

    empty = tmp_path / "empty.wav"
    empty.write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        voxtream3_runner._resolve_reference(str(empty))

    corrupt = tmp_path / "corrupt.wav"
    corrupt.write_bytes(b"not a real wav header")
    with pytest.raises(ValueError, match="Could not read"):
        voxtream3_runner._resolve_reference(str(corrupt))

    short = _write_pcm_wav(tmp_path / "short.wav", 0.4)
    with pytest.raises(ValueError, match="too short"):
        voxtream3_runner._resolve_reference(str(short))

    valid = _write_pcm_wav(tmp_path / "big.wav", 2.0)
    monkeypatch.setattr(voxtream3_runner, "MAX_REFERENCE_BYTES", 1024)
    with pytest.raises(ValueError, match="too large"):
        voxtream3_runner._resolve_reference(str(valid))


def test_configure_runtime_env_cpu_and_windows(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("NO_TORCH_COMPILE", raising=False)

    voxtream3_runner._configure_runtime_env("cpu", platform="win32")
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    assert os.environ["NO_TORCH_COMPILE"] == "1"


def test_wire_espeak_portable_dir(tmp_path, monkeypatch):
    espeak_dir = tmp_path / "espeak-ng"
    data_dir = espeak_dir / "espeak-ng-data"
    data_dir.mkdir(parents=True)
    exe = espeak_dir / "espeak-ng.exe"
    exe.write_bytes(b"")
    dll = espeak_dir / "libespeak-ng.dll"
    dll.write_bytes(b"")

    monkeypatch.setenv("PATH", "")
    monkeypatch.delenv("ESPEAK_DATA_PATH", raising=False)
    monkeypatch.delenv("ESPEAK_LIBRARY", raising=False)
    monkeypatch.setattr(voxtream3_runner.shutil, "which", lambda name: str(exe) if name == "espeak-ng" else None)

    voxtream3_runner._wire_espeak(espeak_dir)
    assert os.environ["PATH"].split(os.pathsep)[0] == str(espeak_dir)
    assert os.environ["ESPEAK_DATA_PATH"] == str(data_dir)
    assert os.environ["ESPEAK_LIBRARY"] == str(dll)


def test_cli_rejects_bad_args_before_model_load(tmp_path):
    out = tmp_path / "out.wav"

    proc = _run_cli("--device", "cpu")
    assert proc.returncode == 1
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["ok"] is False
    assert "required" in payload["error"]

    proc = _run_cli("--text", "Hello.", "--out", str(out), "--device", "mps")
    assert proc.returncode == 1
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["ok"] is False
    assert "unsupported device" in payload["error"]

    proc = _run_cli("--text", "Hello.", "--out", str(out), "--device", "cpu", "--language", "de")
    assert proc.returncode == 1
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["ok"] is False
    assert "language" in payload["error"]

    short = _write_pcm_wav(tmp_path / "too_short.wav", 0.5)
    proc = _run_cli("--text", "Hello.", "--out", str(out), "--device", "cpu", "--reference", str(short))
    assert proc.returncode == 1
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["ok"] is False
    assert "too short" in payload["error"]
    assert not out.exists()
