"""NeuTTS Mini 1 runner: reference handling, stream collection, stdout staying JSON-only."""

import json
import sys
import time
import types
import warnings
from pathlib import Path

import numpy as np
import pytest

RUNNERS_DIR = Path(__file__).resolve().parents[1]
if str(RUNNERS_DIR) not in sys.path:
    sys.path.insert(0, str(RUNNERS_DIR))

import neutts_mini_runner as runner  # noqa: E402


class _FakeTTS:
    sample_rate = 24_000
    last = None

    def __init__(self, folder, **kwargs):
        print("Loading NeuTTS Mini 1 ...")  # upstream prints to stdout
        self.kwargs, self.voices, self.speakers = kwargs, [], []
        _FakeTTS.last = self

    def add_voice(self, name, audio, transcript, language=None):
        self.voices.append((name, transcript, language))

    def infer_stream(self, text, speaker=None):
        print("Using seed 0")
        self.speakers.append(speaker)
        yield np.zeros(0, dtype=np.float32)
        yield np.full(2400, 0.1, dtype=np.float32)
        if text == "too long":
            warnings.warn("the audio stopped at the 30 s limit before the end of the text")


@pytest.fixture
def fake(monkeypatch):
    downloads = []

    def snapshot_download(repo, revision, allow_patterns):
        downloads.append(allow_patterns)
        return "folder"

    monkeypatch.setitem(sys.modules, "neutts", types.SimpleNamespace(NeuTTSMini=_FakeTTS))
    monkeypatch.setitem(sys.modules, "huggingface_hub",
                        types.SimpleNamespace(snapshot_download=snapshot_download))
    # CI's dev requirements have no soundfile
    monkeypatch.setitem(sys.modules, "soundfile", types.SimpleNamespace(
        write=lambda path, audio, sr, subtype: Path(path).write_bytes(b"wav")))
    return downloads


def _lines(capsys):
    return [json.loads(line) for line in capsys.readouterr().out.splitlines()]


def test_preset_run_prints_only_json_and_disables_telemetry(fake, capsys, tmp_path):
    out = tmp_path / "a.wav"
    assert runner.main(["--text", "hola", "--out", str(out), "--language", "es", "--runs", "2"]) == 0
    rows = _lines(capsys)
    assert [r["ok"] for r in rows] == [True, True]
    assert rows[0]["audio_s"] == pytest.approx(0.1)
    assert out.is_file()
    assert _FakeTTS.last.speakers == ["lucia", "lucia"]
    assert _FakeTTS.last.kwargs["telemetry"] is False
    assert runner.ENCODER_FILE not in fake[0]


def test_clone_uses_sibling_transcript_and_fetches_encoder(fake, capsys, tmp_path):
    wav = tmp_path / "ref.wav"
    wav.write_bytes(b"x")
    wav.with_suffix(".txt").write_text(" the words \n", encoding="utf-8")
    args = ["--text", "bonjour", "--out", str(tmp_path / "a.wav"), "--language", "fr"]
    assert runner.main([*args, "--reference", str(wav)]) == 0
    assert _FakeTTS.last.voices == [(runner.CLONE_NAME, "the words", "en")]
    assert _FakeTTS.last.speakers == [runner.CLONE_NAME]
    assert runner.ENCODER_FILE in fake[0]


def test_audio_cut_at_the_limit_is_a_failure(fake, capsys, tmp_path):
    out = tmp_path / "a.wav"
    assert runner.main(["--text", "too long", "--out", str(out)]) == 1
    (row,) = _lines(capsys)
    assert row["ok"] is False and "30 s limit" in row["error"]
    assert not out.exists()


def test_empty_stream_is_a_failure():
    with pytest.raises(RuntimeError, match="0 audio samples"):
        runner.collect_stream(iter([]), time.perf_counter())


@pytest.mark.parametrize("extra", [["--device", "cuda"], ["--language", "xx"],
                                   ["--reference", "missing.wav"]])
def test_bad_arguments_fail_cleanly(fake, capsys, tmp_path, extra):
    assert runner.main(["--text", "x", "--out", str(tmp_path / "a.wav"), *extra]) == 1
    (row,) = _lines(capsys)
    assert row["ok"] is False
