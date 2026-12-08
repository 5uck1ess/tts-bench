"""Tests for VoXtream3 runner validation, pinning, reference bounds, and env setup."""

import hashlib
import io
import json
import os
import subprocess
import sys
import types
import wave
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
RUNNERS_DIR = ROOT / "runners"
if str(RUNNERS_DIR) not in sys.path:
    sys.path.insert(0, str(RUNNERS_DIR))

import voxtream3_runner  # noqa: E402


def _write_pcm_wav(
    path: Path,
    duration_s: float,
    sample_rate: int = 8000,
    sampwidth: int = 1,
) -> Path:
    n_frames = int(round(duration_s * sample_rate))
    silence = b"\x80" if sampwidth == 1 else b"\x00" * sampwidth
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(sampwidth)
        wf.setframerate(sample_rate)
        wf.writeframes(silence * n_frames)
    return path


def _valid_config_dict(**overrides) -> dict:
    cfg = {
        "model_repo": voxtream3_runner.EXPECTED_MODEL_REPO,
        "model_name": voxtream3_runner.EXPECTED_MODEL_NAME,
        "model_config_name": voxtream3_runner.EXPECTED_MODEL_CONFIG_NAME,
        "phoneme_vocab_name": voxtream3_runner.EXPECTED_PHONEME_VOCAB_NAME,
        "model_weight_path": None,
        "model_config_path": None,
        "phoneme_vocab_path": None,
        "mog_input_proj_path": None,
        "gguf_dir": None,
        "mimi_repo": voxtream3_runner.EXPECTED_MIMI_REPO,
        "mimi_name": voxtream3_runner.EXPECTED_MIMI_NAME,
        "mimi_sr": voxtream3_runner.SAMPLE_RATE,
        "spk_enc_sr": voxtream3_runner.SPK_ENC_SAMPLE_RATE,
        "spk_enc_repo": voxtream3_runner.EXPECTED_SPK_ENC_REPO,
        "spk_enc_model": voxtream3_runner.EXPECTED_SPK_ENC_MODEL,
        "spk_enc_model_name": voxtream3_runner.EXPECTED_SPK_ENC_MODEL_NAME,
        "spk_enc_train_type": voxtream3_runner.EXPECTED_SPK_ENC_TRAIN_TYPE,
        "spk_enc_dataset": voxtream3_runner.EXPECTED_SPK_ENC_DATASET,
    }
    cfg.update(overrides)
    return cfg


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


def test_resample_kernel_bytes_and_rate_bounds(tmp_path, monkeypatch):
    # Pathological coprime rate reported in review: 96,001 Hz -> 24 kHz needs ~17.18 GiB.
    explosion = voxtream3_runner._resample_kernel_bytes(96001, 24000)
    assert explosion > 17 * 1024**3

    for std_sr in (8000, 11025, 16000, 22050, 24000, 44100, 48000, 96000, 192000):
        for target_sr in (24000, 16000):
            assert (
                voxtream3_runner._resample_kernel_bytes(std_sr, target_sr)
                <= voxtream3_runner.MAX_RESAMPLE_KERNEL_BYTES
            )
        ok_wav = _write_pcm_wav(tmp_path / f"ok_{std_sr}.wav", 1.2, sample_rate=std_sr)
        assert voxtream3_runner._resolve_reference(str(ok_wav)) == ok_wav.resolve()

    bad_prime = _write_pcm_wav(tmp_path / "prime96001.wav", 3.0, sample_rate=96001, sampwidth=2)
    with pytest.raises(ValueError, match="resample kernel"):
        voxtream3_runner._resolve_reference(str(bad_prime))

    bad_prime_48 = _write_pcm_wav(tmp_path / "prime48001.wav", 2.0, sample_rate=48001, sampwidth=2)
    with pytest.raises(ValueError, match="resample kernel"):
        voxtream3_runner._resolve_reference(str(bad_prime_48))

    low_sr = _write_pcm_wav(tmp_path / "low_4k.wav", 2.0, sample_rate=4000)
    with pytest.raises(ValueError, match="outside supported range"):
        voxtream3_runner._resolve_reference(str(low_sr))

    high_sr = _write_pcm_wav(tmp_path / "high_384k.wav", 2.0, sample_rate=384000)
    with pytest.raises(ValueError, match="outside supported range"):
        voxtream3_runner._resolve_reference(str(high_sr))

    monkeypatch.setattr(voxtream3_runner, "MAX_DECODED_REFERENCE_BYTES", 1000)
    with pytest.raises(ValueError, match="decoded PCM"):
        voxtream3_runner._resolve_reference(str(_write_pcm_wav(tmp_path / "cap.wav", 1.5, 8000)))


def test_cli_rejects_96001hz_reference_before_model_load(tmp_path):
    out = tmp_path / "out.wav"
    bomb = _write_pcm_wav(tmp_path / "bomb_96001.wav", 3.0, sample_rate=96001, sampwidth=2)
    proc = _run_cli("--text", "Hello.", "--out", str(out), "--device", "cpu", "--reference", str(bomb))
    assert proc.returncode == 1
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["ok"] is False
    assert "resample kernel" in payload["error"]
    assert not out.exists()


def test_load_pinned_configs_ignores_cwd_and_validates(tmp_path, monkeypatch):
    cwd_dir = tmp_path / "hostile_cwd"
    (cwd_dir / "configs").mkdir(parents=True)
    (cwd_dir / "configs" / "generator.json").write_text(
        json.dumps(_valid_config_dict(model_repo="herimor/voxtream2.5")),
        encoding="utf-8",
    )
    (cwd_dir / "configs" / "speaking_rate.json").write_text(json.dumps({"bad": True}), encoding="utf-8")

    pkg_dir = tmp_path / "pkg_resources"
    (pkg_dir / "configs").mkdir(parents=True)
    (pkg_dir / "configs" / "generator.json").write_text(
        json.dumps(_valid_config_dict()),
        encoding="utf-8",
    )
    (pkg_dir / "configs" / "speaking_rate.json").write_text(json.dumps({"min": 2, "max": 6}), encoding="utf-8")

    monkeypatch.chdir(cwd_dir)
    cfg, spk_cfg = voxtream3_runner._load_pinned_configs(
        lambda rel: pkg_dir / rel,
        lambda **kw: types.SimpleNamespace(**kw),
    )
    assert cfg.model_repo == voxtream3_runner.EXPECTED_MODEL_REPO
    assert spk_cfg == {"min": 2, "max": 6}

    for field, bad_val in (
        ("model_repo", "herimor/voxtream2.5"),
        ("model_weight_path", "/tmp/evil.safetensors"),
        ("gguf_dir", "/tmp/evil_gguf"),
        ("mimi_repo", "evil/mimi"),
        ("mimi_sr", 16000),
        ("spk_enc_repo", "evil/redimnet2:main"),
    ):
        bad_cfg = types.SimpleNamespace(**_valid_config_dict(**{field: bad_val}))
        with pytest.raises(ValueError, match=field):
            voxtream3_runner._validate_generator_config(bad_cfg)


def test_verify_redimnet2_tree(tmp_path):
    redim_dir = tmp_path / "redim"
    pkg_dir = redim_dir / "redimnet2"
    pkg_dir.mkdir(parents=True)
    init_bytes = b"__all__ = ['ReDimNet2Wrap']\r\n"
    mod_bytes = b"class ReDimNet2Wrap:\n    pass\n"
    (pkg_dir / "__init__.py").write_bytes(init_bytes)
    (pkg_dir / "redimnet2.py").write_bytes(mod_bytes)

    files = ("__init__.py", "redimnet2.py")
    h = hashlib.sha256()
    for rel, raw in zip(files, (init_bytes.replace(b"\r\n", b"\n"), mod_bytes)):
        h.update(rel.encode("utf-8") + b"\n" + raw + b"\0")
    digest = h.hexdigest()

    assert voxtream3_runner._verify_redimnet2_tree(
        redim_dir, expected_py_files=files, expected_sha256=digest
    ) == pkg_dir.resolve()

    (pkg_dir / "redimnet2.py").write_bytes(mod_bytes + b"# tampered\n")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        voxtream3_runner._verify_redimnet2_tree(
            redim_dir, expected_py_files=files, expected_sha256=digest
        )

    (pkg_dir / "redimnet2.py").write_bytes(mod_bytes)
    (pkg_dir / "extra.py").write_bytes(b"x = 1\n")
    with pytest.raises(RuntimeError, match="file set mismatch"):
        voxtream3_runner._verify_redimnet2_tree(
            redim_dir, expected_py_files=files, expected_sha256=digest
        )

    (pkg_dir / "extra.py").unlink()
    (pkg_dir / "native.pyd").write_bytes(b"MZ")
    with pytest.raises(RuntimeError, match="binary extension"):
        voxtream3_runner._verify_redimnet2_tree(
            redim_dir, expected_py_files=files, expected_sha256=digest
        )

    with pytest.raises(FileNotFoundError):
        voxtream3_runner._verify_redimnet2_tree(tmp_path / "missing")


def test_ensure_verified_redimnet2_weights(tmp_path, monkeypatch):
    payload = b"checkpoint-bytes-" * 100
    good_sha = hashlib.sha256(payload).hexdigest()
    good_len = len(payload)

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.close()

    cache_dir = tmp_path / "hub" / "checkpoints"
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(RuntimeError, match="HF_HUB_OFFLINE"):
        voxtream3_runner._ensure_verified_redimnet2_weights(
            cache_dir, expected_bytes=good_len, expected_sha256=good_sha
        )

    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        voxtream3_runner._ensure_verified_redimnet2_weights(
            cache_dir,
            expected_bytes=good_len,
            expected_sha256="0" * 64,
            opener=lambda url: _Resp(payload),
        )
    assert list(cache_dir.glob("*")) == []

    with pytest.raises(RuntimeError, match="exceeded"):
        voxtream3_runner._ensure_verified_redimnet2_weights(
            cache_dir,
            expected_bytes=16,
            expected_sha256=good_sha,
            opener=lambda url: _Resp(payload),
        )
    assert list(cache_dir.glob("*")) == []

    got = voxtream3_runner._ensure_verified_redimnet2_weights(
        cache_dir,
        expected_bytes=good_len,
        expected_sha256=good_sha,
        opener=lambda url: _Resp(payload),
    )
    assert got == payload
    ckpt_file = cache_dir / voxtream3_runner.REDIMNET2_WEIGHT_NAME
    assert ckpt_file.read_bytes() == payload
    assert [p.name for p in cache_dir.iterdir()] == [voxtream3_runner.REDIMNET2_WEIGHT_NAME]

    # Cached corruption check without touching network
    ckpt_file.write_bytes(b"X" + payload[1:])
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        voxtream3_runner._ensure_verified_redimnet2_weights(
            cache_dir, expected_bytes=good_len, expected_sha256=good_sha
        )


def test_ensure_verified_redimnet2_weights_connection_failure_leaves_no_fd_or_tmp(
    tmp_path, monkeypatch
):
    cache_dir = tmp_path / "hub" / "checkpoints"
    opened_fds: list[int] = []
    real_mkstemp = voxtream3_runner.tempfile.mkstemp

    def tracking_mkstemp(*args, **kwargs):
        fd, name = real_mkstemp(*args, **kwargs)
        opened_fds.append(fd)
        return fd, name

    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setattr(voxtream3_runner.tempfile, "mkstemp", tracking_mkstemp)

    def dns_failure(url):
        raise OSError("DNS lookup failed")

    with pytest.raises(OSError, match="DNS lookup failed"):
        voxtream3_runner._ensure_verified_redimnet2_weights(
            cache_dir, expected_bytes=16, expected_sha256="0" * 64, opener=dns_failure
        )

    assert opened_fds == []
    assert not cache_dir.exists()

    # Also confirm that an error after mkstemp closes its fd before unlinking.
    class _ReadBoom:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def read(self, n):
            raise OSError("connection reset mid-stream")

    with pytest.raises(OSError, match="connection reset mid-stream"):
        voxtream3_runner._ensure_verified_redimnet2_weights(
            cache_dir, expected_bytes=16, expected_sha256="0" * 64, opener=lambda url: _ReadBoom()
        )

    assert len(opened_fds) == 1
    with pytest.raises(OSError):
        os.fstat(opened_fds[0])
    assert list(cache_dir.glob("*")) == []


def test_load_pinned_speaker_encoder_uses_verified_bytes_and_weights_only(tmp_path, monkeypatch):
    redim_dir = tmp_path / "redim"
    pkg_dir = redim_dir / "redimnet2"
    pkg_dir.mkdir(parents=True)
    init_src = b"from .redimnet2 import ReDimNet2Wrap\n"
    mod_src = (
        b"class _Res:\n"
        b"    missing_keys = []\n"
        b"    unexpected_keys = []\n"
        b"class _Sub:\n"
        b"    def float(self): self.floated = True\n"
        b"class ReDimNet2Wrap:\n"
        b"    def __init__(self, **kw):\n"
        b"        self.kw = kw\n"
        b"        self.spec = _Sub()\n"
        b"        self.bn = _Sub()\n"
        b"    def load_state_dict(self, sd):\n"
        b"        self.sd = sd\n"
        b"        return _Res()\n"
        b"    def to(self, device, dtype=None):\n"
        b"        self.device = device\n"
        b"        self.dtype = dtype\n"
        b"        return self\n"
        b"    def eval(self): self.evaled = True\n"
    )
    (pkg_dir / "__init__.py").write_bytes(init_src)
    (pkg_dir / "redimnet2.py").write_bytes(mod_src)
    files = ("__init__.py", "redimnet2.py")
    h = hashlib.sha256()
    for rel, raw in zip(files, (init_src, mod_src)):
        h.update(rel.encode("utf-8") + b"\n" + raw + b"\0")
    tree_sha = h.hexdigest()

    raw_ckpt = b"fake-pt-payload"
    cache_dir = tmp_path / "checkpoints"
    cache_dir.mkdir(parents=True)
    (cache_dir / voxtream3_runner.REDIMNET2_WEIGHT_NAME).write_bytes(raw_ckpt)
    weight_sha = hashlib.sha256(raw_ckpt).hexdigest()

    # Simulate an unrelated/poisoned preloaded `redimnet2` module outside pkg_dir
    poison = types.ModuleType("redimnet2")
    poison.__file__ = str(tmp_path / "poison" / "__init__.py")
    monkeypatch.setitem(sys.modules, "redimnet2", poison)
    monkeypatch.delitem(sys.modules, "redimnet2.redimnet2", raising=False)
    monkeypatch.setattr(sys, "path", list(sys.path))

    recorded = {}

    def fake_torch_load(buf, map_location=None, weights_only=None):
        recorded["bytes"] = buf.read()
        recorded["map_location"] = map_location
        recorded["weights_only"] = weights_only
        return {"model_config": {"C": 24}, "state_dict": {"w": [1, 2]}}

    fake_torch = types.SimpleNamespace(
        load=fake_torch_load,
        hub=types.SimpleNamespace(
            load=lambda *a, **kw: (_ for _ in ()).throw(AssertionError("torch.hub.load must not be called")),
            get_dir=lambda: str(tmp_path),
        ),
    )

    cfg = types.SimpleNamespace(**_valid_config_dict())
    try:
        model = voxtream3_runner._load_pinned_speaker_encoder(
            cfg,
            device="cpu",
            dtype="float32",
            redimnet_dir=redim_dir,
            cache_dir=cache_dir,
            torch_mod=fake_torch,
            expected_py_files=files,
            expected_tree_sha256=tree_sha,
            expected_weight_bytes=len(raw_ckpt),
            expected_weight_sha256=weight_sha,
        )
    finally:
        for mod_name in [m for m in list(sys.modules) if m == "redimnet2" or m.startswith("redimnet2.")]:
            sys.modules.pop(mod_name, None)
    assert recorded == {"bytes": raw_ckpt, "map_location": "cpu", "weights_only": True}
    assert model.kw == {"C": 24}
    assert model.sd == {"w": [1, 2]}
    assert model.spec.floated and model.bn.floated and model.evaled
    assert model.device == "cpu" and model.dtype == "float32"
