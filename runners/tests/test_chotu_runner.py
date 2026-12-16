"""Tests for Chotu-TTS v0.3 runner helpers and CLI validation."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
RUNNERS_DIR = ROOT / "runners"
if str(RUNNERS_DIR) not in sys.path:
    sys.path.insert(0, str(RUNNERS_DIR))

import chotu_runner  # noqa: E402


class _FakeSession:
    def __init__(self):
        self.calls = []

    def get_inputs(self):
        return [
            SimpleNamespace(name="phoneme_chunk", type="tensor(int64)", shape=[1, "C"]),
            SimpleNamespace(name="voice_vec", type="tensor(float)", shape=[1, 224]),
            SimpleNamespace(name="commit_len", type="tensor(int64)", shape=[1]),
            SimpleNamespace(name="enc_kv", type="tensor(float)", shape=[4, 2, 1, 4, 60, 24]),
            SimpleNamespace(name="enc_pos", type="tensor(int64)", shape=[1]),
        ]

    def run(self, _outputs, feed):
        chunk = np.asarray(feed["phoneme_chunk"])
        commit = int(np.asarray(feed["commit_len"])[0])
        enc_kv = np.asarray(feed["enc_kv"]).copy()
        enc_pos = np.asarray(feed["enc_pos"]).copy()
        self.calls.append(
            {
                "chunk_ids": chunk.reshape(-1).tolist(),
                "commit": commit,
                "enc_pos_in": int(enc_pos[0]),
            }
        )
        audio = np.full((1, commit * 2), float(enc_pos[0] + 1), dtype=np.float32)
        return [audio, enc_kv + 1.0, enc_pos + commit]


def _run_cli(*extra_args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(RUNNERS_DIR / "chotu_runner.py"), *extra_args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_encode_phonemes_wraps_bos_eos_and_drops_unknowns():
    vocab = {"h": 50, "ˈ": 156, "a": 43, "ɪ": 102, ".": 4}
    assert chotu_runner.encode_phonemes("hˈa?ɪ.", vocab) == [0, 50, 156, 43, 102, 4, 0]
    assert chotu_runner.encode_phonemes("", vocab) == [0, 0]


def test_init_states_dtypes_and_dynamic_dims():
    sess = SimpleNamespace(
        get_inputs=lambda: [
            SimpleNamespace(name="phoneme_chunk", type="tensor(int64)", shape=[1, "C"]),
            SimpleNamespace(name="voice_vec", type="tensor(float)", shape=[1, 224]),
            SimpleNamespace(name="commit_len", type="tensor(int64)", shape=[1]),
            SimpleNamespace(name="enc_kv", type="tensor(float)", shape=[2, "B", 4]),
            SimpleNamespace(name="noise_pos", type="tensor(int64)", shape=[1]),
        ]
    )
    names, states = chotu_runner.init_states(sess)
    assert names == ["enc_kv", "noise_pos"]
    assert states["enc_kv"].shape == (2, 1, 4)
    assert states["enc_kv"].dtype == np.float32
    assert np.all(states["enc_kv"] == 0)
    assert states["noise_pos"].shape == (1,)
    assert states["noise_pos"].dtype == np.int64
    assert np.all(states["noise_pos"] == 0)


def test_synthesize_stream_chunking_lookahead_and_fresh_states():
    sess = _FakeSession()
    voice = np.zeros((1, 224), dtype=np.float32)
    ids = list(range(1, 20))  # 19 tokens -> commits 8, 8, 3 with lookahead 8

    chunks_first = list(chotu_runner.synthesize_stream(sess, ids, voice))
    assert [c.tolist() for c in chunks_first] == [
        [1.0] * 16,
        [9.0] * 16,
        [17.0] * 6,
    ]
    assert sess.calls == [
        {"chunk_ids": list(range(1, 17)), "commit": 8, "enc_pos_in": 0},
        {"chunk_ids": list(range(9, 20)), "commit": 8, "enc_pos_in": 8},
        {"chunk_ids": list(range(17, 20)), "commit": 3, "enc_pos_in": 16},
    ]

    # A second call on the same session must start from zeroed states again.
    sess.calls.clear()
    chunks_second = list(chotu_runner.synthesize_stream(sess, ids, voice))
    assert len(chunks_second) == len(chunks_first)
    assert all(np.array_equal(a, b) for a, b in zip(chunks_first, chunks_second))
    assert sess.calls[0]["enc_pos_in"] == 0


def test_synthesize_stream_validates_chunk_params():
    sess = _FakeSession()
    voice = np.zeros((1, 224), dtype=np.float32)
    with pytest.raises(ValueError, match="chunk_size"):
        list(chotu_runner.synthesize_stream(sess, [0, 0], voice, chunk_size=0))
    with pytest.raises(ValueError, match="lookahead"):
        list(chotu_runner.synthesize_stream(sess, [0, 0], voice, lookahead=-1))


@pytest.mark.parametrize(
    ("args", "expected_error"),
    [
        (["--device", "cpu"], "either --stdin or both --text and --out are required"),
        (["--text", "hi", "--out", "out.wav", "--language", "fr"], "English-only"),
        (["--text", "hi", "--out", "out.wav", "--device", "cuda"], "CPU-only"),
    ],
)
def test_cli_rejects_invalid_args_before_model_load(args, expected_error):
    proc = _run_cli(*args)
    assert proc.returncode == 1
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["ok"] is False
    assert payload["run_index"] == 0
    assert expected_error in payload["error"]
