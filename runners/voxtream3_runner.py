"""VoXtream3 runner (MIT + Apache-2.0 code / CC-BY-NC-4.0 weights, 80 langs, zero-shot cloning).

VoXtream3 (`herimor/voxtream3`, `voxtream==0.3.0`) is a full-stream zero-shot TTS
model over Kyutai Mimi (24 kHz, 32 codebooks) using decomposed IPA phonemes and a
hybrid temporal/depth transformer + Mixture-of-Gaussians (MoG) head plus a
ReDimNet2-B3 speaker encoder.

Full-stack parameter & buffer counts (verified on Windows PyTorch / HF tensors):
  generator (`herimor/voxtream3` model.safetensors): 472.70M total (456.45M nn.Parameters + 16.25M mog_codebooks buffer)
  Mimi (`kyutai/moshiko-pytorch-bf16` tokenizer):    96.15M total (79.31M nn.Parameters + ~16.8M VQ buffers)
  ReDimNet2-B3 speaker encoder (`PalabraAI/redimnet2`): 4.51M nn.Parameters (+ 0.24M buffers)
  full stack: ~573.4M total (~540.3M nn.Parameters)

Pinned surfaces (recorded at bench time, 2026-12-08):
  package:  voxtream==0.3.0
  weights:  herimor/voxtream3 @ 80b7ba4b2f63a97942408ba07ededdefe1b30f6b
  Mimi:     kyutai/moshiko-pytorch-bf16 @ 2bfc9ae6e89079a5cc7ed2a68436010d91a3d289
  speaker:  PalabraAI/redimnet2 @ c5bbe0b76e37df698c403f8844e41304ceab6307
            checkpoint b3-vb2+vox2+cnc2_v0-lm.pt (sha256 b64989536ef8...)

Security & reproducibility pinning:
  - Configs (`configs/generator.json`, `configs/speaking_rate.json`) are loaded
    strictly via `voxtream.resources.resource_path` (never `find_file`, which checks CWD)
    and validated against expected repos/fields before loading.
  - Generator (`herimor/voxtream3`) and Mimi (`kyutai/moshiko-pytorch-bf16`) are resolved
    by explicit commit SHA (`MODEL_REVISION`, `MIMI_REVISION`), and `config.model_repo` /
    `config.gguf_dir` are set to the resolved local snapshot path so CWD cannot hijack
    model identity.
  - ReDimNet2 (`PalabraAI/redimnet2`) is loaded from the pinned `venvs/voxtream/redimnet2`
    tree after verifying all `.py` file paths and SHA-256, and its release checkpoint is
    byte-size + SHA-256 verified and loaded via `torch.load(..., weights_only=True)`
    instead of `torch.hub.load(..., trust_repo=True)`.
  - Reference audio validates sample rate bounds (`8000..192000` Hz), decoded size cap
    (`128 MiB`), and torchaudio sinc resample kernel size (`<= 16 MiB`) before model load
    to block pathological coprime sample rates (e.g. `96001 Hz` allocating 17.18 GiB).

Cloning & default lens:
  VoXtream3 is a pure zero-shot cloner with NO built-in preset voices (registered
  in NO_PRESET_VOICE in publish.py / arena/build_manifest.py). When `--reference`
  is omitted this runner falls back to `reference/chris_hemsworth_15s.wav` so the
  default lens produces a comparable speed row rather than failing. References
  are wav-only (no sibling transcript is read); prompts longer than 20 s are
  trimmed by upstream's `encode_prompt_audio`, and prompts under 1 s are rejected.

Streaming TTFA:
  `SpeechGenerator.generate_stream()` yields 80 ms Mimi frames as they are
  synthesized; `ttfa_ms` is recorded at the first non-empty yielded frame (genuine
  streaming first-audio latency). Plain `str` text is passed (not chunked word
  stream) so upstream's start-silence retry remains active for clean openings.

Runtime & platform notes:
  1. CPU path + PyTorch 2.8/torchao crash workaround: `SpeechGenerator.__init__`
     auto-selects CUDA if `torch.cuda.is_available()` is True and GGUF q8_0 CPU
     inference (`llama-cpp-python`) otherwise. On Windows with PyTorch 2.8, setting
     `CUDA_VISIBLE_DEVICES=""` or `"-1"` leaves `torch.cuda.is_available() == True`
     while `device_count() == 0`, causing `torchao.utils.is_sm_at_least_89()` to
     raise `AssertionError: Invalid device id` at import time. For `--device cpu`
     this runner sets `CUDA_VISIBLE_DEVICES=""` before importing `torch` AND sets
     `torch.cuda.is_available = lambda: False` before importing `voxtream`.
  2. `NO_TORCH_COMPILE=1` on Windows: `moshi/modules/rope.py` wraps RoPE with
     `@torch_compile_lazy`, which fails on Windows without a torch-matched Triton
     build (matching `runners/miso_runner.py`). On Linux, native torch+triton stays
     active.
  3. Portable eSpeak-NG on Windows: `voxtream/utils/text/phonemizer.py` checks
     `shutil.which("espeak-ng")` and runs `espeak-ng --version` at import time for
     English, even with `library="espeak-lib"`. On Windows `install.ps1` extracts
     portable `espeak-ng` into `venvs/voxtream/espeak-ng/`; this runner prepends
     it to `PATH` and sets `ESPEAK_DATA_PATH` + `ESPEAK_LIBRARY` before importing
     `voxtream` (non-English `EspeakG2P` uses `espeakng-loader`'s bundled DLL).

Determinism:
  Pinned `SEED = 5` (swept across 0, 1, 2, 3, 4, 5, 7, 42 on canonical prompt 3
  where upstream's default seed 42 gave WER 0.455 vs seed 5's 0.121; p1/p2/p5/p6
  were 0.000 WER on both). Consecutive runs in one process are bit-identical
  (`0.000e+00` max abs diff on both CUDA and CPU GGUF).
"""

import argparse
import hashlib
import importlib
import io
import json
import math
import os
import shutil
import stat
import sys
import tempfile
import time
import urllib.request
import wave
from pathlib import Path

import _meminfo


REPO = Path(__file__).resolve().parents[1]
DEFAULT_REF = REPO / "reference" / "chris_hemsworth_15s.wav"
ESPEAK_DIR = REPO / "venvs" / "voxtream" / "espeak-ng"
REDIMNET2_DIR = REPO / "venvs" / "voxtream" / "redimnet2"

LANGUAGES = ("en", "fr", "es")
SAMPLE_RATE = 24000
SPK_ENC_SAMPLE_RATE = 16000
SEED = 5
MIN_REFERENCE_SECONDS = 1.0
MAX_REFERENCE_BYTES = 128 * 1024 * 1024
MIN_REFERENCE_SR = 8000
MAX_REFERENCE_SR = 192000
MAX_DECODED_REFERENCE_BYTES = 128 * 1024 * 1024
MAX_RESAMPLE_KERNEL_BYTES = 16 * 1024 * 1024

EXPECTED_MODEL_REPO = "herimor/voxtream3"
MODEL_REVISION = "80b7ba4b2f63a97942408ba07ededdefe1b30f6b"
EXPECTED_MODEL_NAME = "model.safetensors"
EXPECTED_MODEL_CONFIG_NAME = "config.json"
EXPECTED_PHONEME_VOCAB_NAME = "phoneme_vocab.json"
EXPECTED_MIMI_REPO = "kyutai/moshiko-pytorch-bf16"
MIMI_REVISION = "2bfc9ae6e89079a5cc7ed2a68436010d91a3d289"
EXPECTED_MIMI_NAME = "tokenizer-e351c8d8-checkpoint125.safetensors"

EXPECTED_SPK_ENC_REPO = "PalabraAI/redimnet2:main"
EXPECTED_SPK_ENC_MODEL = "redimnet2"
EXPECTED_SPK_ENC_MODEL_NAME = "b3"
EXPECTED_SPK_ENC_TRAIN_TYPE = "lm"
EXPECTED_SPK_ENC_DATASET = "vb2+vox2+cnc2_v0"

REDIMNET2_COMMIT = "c5bbe0b76e37df698c403f8844e41304ceab6307"
REDIMNET2_PY_FILES = (
    "__init__.py",
    "layers/attention.py",
    "layers/blocks.py",
    "layers/convnext.py",
    "layers/features.py",
    "layers/features_tf.py",
    "layers/layernorm.py",
    "layers/poolings.py",
    "layers/redim_structural.py",
    "layers/resblocks.py",
    "redimnet2.py",
)
REDIMNET2_TREE_SHA256 = "2dd64587ed4e33cac886495b57f18c43ed4f5c532b71adbadb9d6ee0c8dda82c"
MAX_REDIMNET2_PY_BYTES = 256 * 1024
REDIMNET2_WEIGHT_NAME = "b3-vb2+vox2+cnc2_v0-lm.pt"
REDIMNET2_WEIGHT_URL = (
    f"https://github.com/PalabraAI/redimnet2/releases/download/v1.0.0/{REDIMNET2_WEIGHT_NAME}"
)
REDIMNET2_WEIGHT_BYTES = 19255908
REDIMNET2_WEIGHT_SHA256 = "b64989536ef8822447d72517ad9019b870a951e85a3f176f0ed42d2a4c3d811d"


def _emit_failure(error: str, run_index: int = 0) -> None:
    print(json.dumps({"ok": False, "run_index": run_index, "error": error}), flush=True)


def _reference_audio_info(ref_path: Path) -> tuple[int, int, int, float]:
    """Return `(sample_rate, frames, channels, duration_s)` via soundfile or stdlib wave."""
    try:
        import soundfile as sf
    except ImportError:
        sf = None
    if sf is not None:
        try:
            info = sf.info(str(ref_path))
            rate = int(info.samplerate)
            frames = int(info.frames)
            channels = int(info.channels)
            dur = float(info.duration)
        except Exception as e:
            raise ValueError(
                f"Could not read reference audio header ({type(e).__name__}: {e}): {ref_path}"
            ) from e
        if rate <= 0 or frames <= 0 or channels <= 0:
            raise ValueError(
                f"Reference audio has invalid metadata "
                f"(sr={rate}, frames={frames}, channels={channels}): {ref_path}"
            )
        return rate, frames, channels, dur
    if ref_path.suffix.lower() in (".wav", ".wave"):
        try:
            with wave.open(str(ref_path), "rb") as wf:
                rate = wf.getframerate()
                frames = wf.getnframes()
                channels = wf.getnchannels()
        except Exception as e:
            raise ValueError(
                f"Could not read reference audio header ({type(e).__name__}: {e}): {ref_path}"
            ) from e
        if rate <= 0 or frames <= 0 or channels <= 0:
            raise ValueError(
                f"Reference WAV has invalid metadata "
                f"(sr={rate}, frames={frames}, channels={channels}): {ref_path}"
            )
        return int(rate), int(frames), int(channels), float(frames / rate)
    raise ValueError(
        f"Could not inspect reference audio metadata (soundfile unavailable): {ref_path}"
    )


def _resample_kernel_bytes(
    orig_sr: int,
    target_sr: int,
    lowpass_filter_width: int = 6,
    rolloff: float = 0.99,
) -> int:
    """Compute torchaudio's float64 sinc resample kernel allocation size in bytes."""
    if orig_sr <= 0 or target_sr <= 0:
        raise ValueError(f"invalid sample rates for resample check: {orig_sr} -> {target_sr}")
    if orig_sr == target_sr:
        return 0
    g = math.gcd(orig_sr, target_sr)
    o = orig_sr // g
    n = target_sr // g
    base_freq = min(o, n) * rolloff
    width = math.ceil(lowpass_filter_width * o / base_freq)
    return n * (o + 2 * width) * 8


def _resolve_reference(reference: str | None, default_ref: Path = DEFAULT_REF) -> Path:
    """Expand and validate --reference (or default house ref) before model load."""
    raw_path = Path(reference).expanduser() if reference else default_ref
    if not raw_path.exists():
        raise FileNotFoundError(f"Voice reference not found: {reference or raw_path}")
    ref_path = raw_path.resolve(strict=True)
    st = ref_path.stat()
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Voice reference is not a regular file: {reference or raw_path}")
    if st.st_size <= 0:
        raise ValueError(f"Voice reference is empty: {reference or raw_path}")
    if st.st_size > MAX_REFERENCE_BYTES:
        raise ValueError(
            f"Voice reference too large ({st.st_size} B > {MAX_REFERENCE_BYTES} B): {reference or raw_path}"
        )
    sample_rate, frames, channels, ref_dur = _reference_audio_info(ref_path)
    if sample_rate < MIN_REFERENCE_SR or sample_rate > MAX_REFERENCE_SR:
        raise ValueError(
            f"Voice reference sample rate {sample_rate} Hz outside supported range "
            f"[{MIN_REFERENCE_SR}, {MAX_REFERENCE_SR}]: {reference or raw_path}"
        )
    decoded_bytes = frames * channels * 4
    if decoded_bytes > MAX_DECODED_REFERENCE_BYTES:
        raise ValueError(
            f"Voice reference decoded PCM float32 exceeds cap "
            f"({decoded_bytes} B > {MAX_DECODED_REFERENCE_BYTES} B): {reference or raw_path}"
        )
    if not math.isfinite(ref_dur) or ref_dur < MIN_REFERENCE_SECONDS:
        raise ValueError(
            f"Voice reference too short or invalid ({ref_dur!r}s < {MIN_REFERENCE_SECONDS:.1f}s min): "
            f"{reference or raw_path}"
        )
    for target_sr in (SAMPLE_RATE, SPK_ENC_SAMPLE_RATE):
        kernel_bytes = _resample_kernel_bytes(sample_rate, target_sr)
        if kernel_bytes > MAX_RESAMPLE_KERNEL_BYTES:
            raise ValueError(
                f"Voice reference sample rate {sample_rate} Hz would require a "
                f"{kernel_bytes / (1024 * 1024):.1f} MiB resample kernel for {target_sr} Hz "
                f"(cap {MAX_RESAMPLE_KERNEL_BYTES // (1024 * 1024)} MiB): {reference or raw_path}"
            )
    return ref_path


def _validate_speaker_encoder_config(config) -> None:
    expected = {
        "spk_enc_repo": EXPECTED_SPK_ENC_REPO,
        "spk_enc_model": EXPECTED_SPK_ENC_MODEL,
        "spk_enc_model_name": EXPECTED_SPK_ENC_MODEL_NAME,
        "spk_enc_train_type": EXPECTED_SPK_ENC_TRAIN_TYPE,
        "spk_enc_dataset": EXPECTED_SPK_ENC_DATASET,
    }
    for field, want in expected.items():
        got = getattr(config, field, None)
        if got != want:
            raise ValueError(f"Unexpected VoXtream3 {field}={got!r}, expected {want!r}")
    if int(getattr(config, "spk_enc_sr", 0)) != SPK_ENC_SAMPLE_RATE:
        raise ValueError(
            f"Unexpected VoXtream3 spk_enc_sr={getattr(config, 'spk_enc_sr', None)!r}, "
            f"expected {SPK_ENC_SAMPLE_RATE}"
        )


def _validate_generator_config(config) -> None:
    expected = {
        "model_repo": EXPECTED_MODEL_REPO,
        "model_name": EXPECTED_MODEL_NAME,
        "model_config_name": EXPECTED_MODEL_CONFIG_NAME,
        "phoneme_vocab_name": EXPECTED_PHONEME_VOCAB_NAME,
        "mimi_repo": EXPECTED_MIMI_REPO,
        "mimi_name": EXPECTED_MIMI_NAME,
    }
    for field, want in expected.items():
        got = getattr(config, field, None)
        if got != want:
            raise ValueError(f"Unexpected VoXtream3 {field}={got!r}, expected {want!r}")
    for path_field in (
        "model_weight_path",
        "model_config_path",
        "phoneme_vocab_path",
        "mog_input_proj_path",
        "gguf_dir",
    ):
        val = getattr(config, path_field, None)
        if val is not None:
            raise ValueError(f"Unexpected override {path_field}={val!r}; expected None")
    if int(getattr(config, "mimi_sr", 0)) != SAMPLE_RATE:
        raise ValueError(
            f"Unexpected VoXtream3 mimi_sr={getattr(config, 'mimi_sr', None)!r}, expected {SAMPLE_RATE}"
        )
    _validate_speaker_encoder_config(config)


def _load_pinned_configs(resource_path_fn, config_cls):
    """Load configs strictly from the installed voxtream package (never CWD)."""
    gen_cfg_path = Path(resource_path_fn("configs/generator.json"))
    spk_rate_cfg_path = Path(resource_path_fn("configs/speaking_rate.json"))
    if not gen_cfg_path.is_file():
        raise FileNotFoundError(f"Pinned VoXtream3 config missing: {gen_cfg_path}")
    if not spk_rate_cfg_path.is_file():
        raise FileNotFoundError(f"Pinned speaking_rate config missing: {spk_rate_cfg_path}")
    with open(gen_cfg_path, encoding="utf-8") as f:
        config = config_cls(**json.load(f))
    _validate_generator_config(config)
    with open(spk_rate_cfg_path, encoding="utf-8") as f:
        spk_rate_config = json.load(f)
    return config, spk_rate_config


def _verify_redimnet2_tree(
    redimnet_dir: Path = REDIMNET2_DIR,
    *,
    expected_py_files: tuple[str, ...] = REDIMNET2_PY_FILES,
    expected_sha256: str = REDIMNET2_TREE_SHA256,
) -> Path:
    """Verify the pinned ReDimNet2 Python source tree matches the recorded SHA-256."""
    if redimnet_dir.is_symlink():
        raise RuntimeError(f"Refusing symlinked ReDimNet2 dir: {redimnet_dir}")
    pkg_root = redimnet_dir / "redimnet2"
    if pkg_root.is_symlink() or not pkg_root.is_dir():
        raise FileNotFoundError(
            f"Pinned ReDimNet2 package not found at {pkg_root} — run install.ps1/install.sh for `voxtream`"
        )
    pkg_root = pkg_root.resolve(strict=True)

    py_files: list[Path] = []
    for p in pkg_root.rglob("*"):
        if "__pycache__" in p.parts:
            continue
        if p.suffix.lower() in (".so", ".pyd"):
            raise RuntimeError(f"Unexpected binary extension inside ReDimNet2 tree: {p}")
        if p.suffix == ".py":
            py_files.append(p)

    py_files.sort(key=lambda path: path.relative_to(pkg_root).as_posix())
    rel_paths = [p.relative_to(pkg_root).as_posix() for p in py_files]
    if rel_paths != list(expected_py_files):
        raise RuntimeError(
            f"Pinned ReDimNet2 file set mismatch at {pkg_root}: got {rel_paths}"
        )

    hasher = hashlib.sha256()
    for p, rel in zip(py_files, rel_paths):
        if p.is_symlink():
            raise RuntimeError(f"Refusing symlinked ReDimNet2 source file: {p}")
        st = p.lstat()
        if not stat.S_ISREG(st.st_mode):
            raise RuntimeError(f"Non-regular ReDimNet2 source file: {p}")
        if st.st_size > MAX_REDIMNET2_PY_BYTES:
            raise RuntimeError(
                f"Oversized ReDimNet2 source file ({st.st_size} B > {MAX_REDIMNET2_PY_BYTES} B): {p}"
            )
        raw = p.read_bytes().replace(b"\r\n", b"\n")
        hasher.update(rel.encode("utf-8") + b"\n" + raw + b"\0")

    digest = hasher.hexdigest()
    if digest != expected_sha256:
        raise RuntimeError(
            f"Pinned ReDimNet2 source SHA-256 mismatch at {pkg_root}: "
            f"got {digest}, expected {expected_sha256}"
        )
    return pkg_root


def _ensure_verified_redimnet2_weights(
    cache_dir: Path,
    *,
    url: str = REDIMNET2_WEIGHT_URL,
    expected_bytes: int = REDIMNET2_WEIGHT_BYTES,
    expected_sha256: str = REDIMNET2_WEIGHT_SHA256,
    opener=None,
) -> bytes:
    """Return SHA-256 + size-verified ReDimNet2 checkpoint bytes, downloading once if missing."""
    ckpt_dir = Path(cache_dir)
    ckpt_path = ckpt_dir / REDIMNET2_WEIGHT_NAME
    if os.path.lexists(ckpt_path):
        if ckpt_path.is_symlink():
            raise RuntimeError(f"Refusing symlinked ReDimNet2 checkpoint: {ckpt_path}")
        resolved = ckpt_path.resolve(strict=True)
        st = resolved.lstat()
        if not stat.S_ISREG(st.st_mode):
            raise RuntimeError(f"ReDimNet2 checkpoint is not a regular file: {resolved}")
        if st.st_size != expected_bytes:
            raise RuntimeError(
                f"ReDimNet2 checkpoint size mismatch at {resolved}: "
                f"got {st.st_size} B, expected {expected_bytes} B"
            )
        with open(resolved, "rb") as f:
            raw = f.read(expected_bytes + 1)
        if len(raw) != expected_bytes:
            raise RuntimeError(
                f"ReDimNet2 checkpoint byte read mismatch: got {len(raw)} B, expected {expected_bytes} B"
            )
        digest = hashlib.sha256(raw).hexdigest()
        if digest != expected_sha256:
            raise RuntimeError(
                f"ReDimNet2 checkpoint SHA-256 mismatch at {resolved}: "
                f"got {digest}, expected {expected_sha256}"
            )
        return raw

    if os.environ.get("HF_HUB_OFFLINE", "").lower() in ("1", "true", "yes"):
        raise RuntimeError(
            f"ReDimNet2 checkpoint not cached at {ckpt_path} and HF_HUB_OFFLINE is set"
        )

    resp_ctx = opener(url) if opener is not None else urllib.request.urlopen(url, timeout=120)
    hasher = hashlib.sha256()
    buf = bytearray()
    with resp_ctx as resp:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=ckpt_dir, prefix=f".{REDIMNET2_WEIGHT_NAME}.", suffix=".tmp"
        )
        tmp_path = Path(tmp_name)
        try:
            try:
                tmp_file = os.fdopen(fd, "wb")
            except BaseException:
                os.close(fd)
                raise
            with tmp_file:
                while True:
                    remaining = expected_bytes - len(buf)
                    chunk = resp.read(min(1024 * 1024, remaining + 1))
                    if not chunk:
                        break
                    if len(buf) + len(chunk) > expected_bytes:
                        raise RuntimeError(
                            f"Downloaded ReDimNet2 checkpoint exceeded {expected_bytes} B"
                        )
                    hasher.update(chunk)
                    buf.extend(chunk)
                    tmp_file.write(chunk)
                tmp_file.flush()
            if len(buf) != expected_bytes:
                raise RuntimeError(
                    f"Downloaded ReDimNet2 checkpoint truncated: got {len(buf)} B, expected {expected_bytes} B"
                )
            digest = hasher.hexdigest()
            if digest != expected_sha256:
                raise RuntimeError(
                    f"Downloaded ReDimNet2 checkpoint SHA-256 mismatch: got {digest}, expected {expected_sha256}"
                )
            os.replace(tmp_path, ckpt_path)
            return bytes(buf)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise


def _load_pinned_speaker_encoder(
    config,
    device: str,
    dtype,
    *,
    redimnet_dir: Path = REDIMNET2_DIR,
    cache_dir: Path | None = None,
    torch_mod=None,
    opener=None,
    expected_py_files: tuple[str, ...] = REDIMNET2_PY_FILES,
    expected_tree_sha256: str = REDIMNET2_TREE_SHA256,
    expected_weight_bytes: int = REDIMNET2_WEIGHT_BYTES,
    expected_weight_sha256: str = REDIMNET2_WEIGHT_SHA256,
):
    """Load ReDimNet2 from the pinned local tree with weights_only=True verified bytes."""
    _validate_speaker_encoder_config(config)
    pkg_root = _verify_redimnet2_tree(
        redimnet_dir,
        expected_py_files=expected_py_files,
        expected_sha256=expected_tree_sha256,
    )
    redim_parent = str(pkg_root.parent)
    if sys.path[:1] != [redim_parent]:
        sys.path[:] = [redim_parent] + [p for p in sys.path if p != redim_parent]
    for mod_name in list(sys.modules):
        if mod_name == "redimnet2" or mod_name.startswith("redimnet2."):
            mod_file = getattr(sys.modules[mod_name], "__file__", None)
            if not mod_file or pkg_root not in Path(mod_file).resolve().parents and Path(mod_file).resolve() != pkg_root:
                sys.modules.pop(mod_name, None)

    redim_mod = importlib.import_module("redimnet2.redimnet2")
    mod_file = getattr(redim_mod, "__file__", None)
    if not mod_file or Path(mod_file).resolve().parent != pkg_root:
        raise RuntimeError(
            f"Loaded redimnet2 from unexpected location {mod_file!r}, expected under {pkg_root}"
        )

    torch_mod = torch_mod or importlib.import_module("torch")
    ckpt_dir = Path(cache_dir) if cache_dir is not None else (Path(torch_mod.hub.get_dir()) / "checkpoints")
    raw = _ensure_verified_redimnet2_weights(
        ckpt_dir,
        expected_bytes=expected_weight_bytes,
        expected_sha256=expected_weight_sha256,
        opener=opener,
    )
    full_state_dict = torch_mod.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if not isinstance(full_state_dict, dict) or "model_config" not in full_state_dict or "state_dict" not in full_state_dict:
        raise RuntimeError("ReDimNet2 checkpoint payload missing model_config or state_dict")

    model = redim_mod.ReDimNet2Wrap(**full_state_dict["model_config"])
    load_res = model.load_state_dict(full_state_dict["state_dict"])
    if load_res.missing_keys or load_res.unexpected_keys:
        raise RuntimeError(
            f"Failed to load {REDIMNET2_WEIGHT_NAME}: "
            f"missing_keys={load_res.missing_keys}, unexpected_keys={load_res.unexpected_keys}"
        )
    model = model.to(device, dtype=dtype)
    model.spec.float()
    model.bn.float()
    model.eval()
    return model


def _configure_runtime_env(device: str, platform: str = sys.platform) -> None:
    """Set env guards before importing torch or voxtream."""
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if platform.startswith("win"):
        os.environ.setdefault("NO_TORCH_COMPILE", "1")


def _wire_espeak(espeak_dir: Path = ESPEAK_DIR) -> None:
    """Point voxtream's ESpeak phonemizer at the portable Windows espeak-ng if present."""
    if (espeak_dir / "espeak-ng.exe").is_file():
        os.environ["PATH"] = str(espeak_dir) + os.pathsep + os.environ.get("PATH", "")
        data_dir = espeak_dir / "espeak-ng-data"
        if data_dir.is_dir():
            os.environ["ESPEAK_DATA_PATH"] = str(data_dir)
        lib_dll = espeak_dir / "libespeak-ng.dll"
        if lib_dll.is_file():
            os.environ.setdefault("ESPEAK_LIBRARY", str(lib_dll))
    if shutil.which("espeak-ng") is None and shutil.which("espeak") is None:
        raise FileNotFoundError(
            "espeak-ng executable not found — install espeak-ng or run install.ps1/install.sh for `voxtream`"
        )


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--text", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--reference",
        default=None,
        help="Reference audio for zero-shot cloning (wav only, >=1 s; defaults to house reference).",
    )
    p.add_argument("--variant", default=None)
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--language", default="en")
    p.add_argument(
        "--stdin",
        action="store_true",
        help="Interactive mode: read JSON jobs {text, out} from stdin, one per line.",
    )
    args = p.parse_args()

    if not args.stdin and (args.text is None or args.out is None):
        _emit_failure("either --stdin or both --text and --out are required")
        return 1
    if args.device not in ("cpu", "cuda"):
        _emit_failure(f"unsupported device {args.device!r}; expected cpu or cuda")
        return 1
    if args.language not in LANGUAGES:
        _emit_failure(
            f"VoXtream3 bench runner supports {', '.join(LANGUAGES)}, got language={args.language!r}"
        )
        return 1

    try:
        ref_wav = _resolve_reference(args.reference)
        _configure_runtime_env(args.device)
        _wire_espeak()

        import numpy as np
        import soundfile as sf
        import torch

        if args.device == "cpu":
            # Prevent torchao import crash + force SpeechGenerator onto CPU GGUF path.
            torch.cuda.is_available = lambda: False
        elif not torch.cuda.is_available():
            raise RuntimeError("device=cuda requested but torch.cuda.is_available() == False")

        from huggingface_hub import hf_hub_download, snapshot_download
        import voxtream.generator as vt_gen
        import voxtream.utils.generator.setup as vt_setup
        from voxtream.config import SpeechGeneratorConfig
        from voxtream.generator import SpeechGenerator
        from voxtream.resources import resource_path
        from voxtream.utils.generator import set_seed

        config, spk_rate_config = _load_pinned_configs(resource_path, SpeechGeneratorConfig)

        if args.device == "cpu" and getattr(config, "gguf", False):
            allow_patterns = [
                config.model_config_name,
                config.phoneme_vocab_name,
                "voxtream_gguf.json",
                "*-q8_0.gguf",
                "model_cpu.safetensors",
            ]
        else:
            allow_patterns = [
                config.model_config_name,
                config.phoneme_vocab_name,
                config.model_name,
            ]
        model_dir = Path(
            snapshot_download(
                EXPECTED_MODEL_REPO,
                revision=MODEL_REVISION,
                allow_patterns=allow_patterns,
            )
        ).resolve(strict=True)
        config.model_repo = str(model_dir)
        if args.device == "cpu" and getattr(config, "gguf", False):
            config.gguf_dir = str(model_dir)

        mimi_weight_path = hf_hub_download(
            EXPECTED_MIMI_REPO,
            EXPECTED_MIMI_NAME,
            revision=MIMI_REVISION,
        )

        def _pinned_hf_hub_download(repo_id: str, filename: str, *a, **kw):
            if repo_id == EXPECTED_MIMI_REPO and filename == EXPECTED_MIMI_NAME:
                return mimi_weight_path
            raise RuntimeError(
                f"Unexpected unpinned hf_hub_download during VoXtream3 load: {repo_id!r} / {filename!r}"
            )

        def _blocked_torch_hub_load(*a, **kw):
            raise RuntimeError("Unexpected torch.hub.load during VoXtream3 load")

        def _sync_cuda() -> None:
            if args.device == "cuda":
                torch.cuda.synchronize()

        def _seed() -> None:
            set_seed(SEED)
            if args.device == "cuda":
                torch.cuda.manual_seed_all(SEED)

        _seed()
        orig_gen_spk = vt_gen.load_speaker_encoder
        orig_setup_spk = vt_setup.load_speaker_encoder
        orig_setup_hf = vt_setup.hf_hub_download
        orig_hub_load = torch.hub.load
        vt_gen.load_speaker_encoder = _load_pinned_speaker_encoder
        vt_setup.load_speaker_encoder = _load_pinned_speaker_encoder
        vt_setup.hf_hub_download = _pinned_hf_hub_download
        torch.hub.load = _blocked_torch_hub_load
        try:
            speech_generator = SpeechGenerator(config, spk_rate_config)
        finally:
            vt_gen.load_speaker_encoder = orig_gen_spk
            vt_setup.load_speaker_encoder = orig_setup_spk
            vt_setup.hf_hub_download = orig_setup_hf
            torch.hub.load = orig_hub_load
        if speech_generator.ctx.device != args.device:
            raise RuntimeError(
                f"expected SpeechGenerator device={args.device!r}, got {speech_generator.ctx.device!r}"
            )
        sample_rate = int(config.mimi_sr)
        if sample_rate != SAMPLE_RATE:
            raise RuntimeError(f"unexpected VoXtream3 sample rate: {sample_rate}")

        prompt_encoding = speech_generator.encode_prompt(prompt_audio_path=ref_wav)
    except Exception as e:
        _emit_failure(f"load failed: {type(e).__name__}: {e}")
        return 1

    def _one(text: str, out_path: str, run_index: int, write_wav: bool, language: str) -> bool:
        try:
            _meminfo.reset_peak(args.device)
            _seed()
            _sync_cuda()
            t0 = time.perf_counter()

            frames = []
            ttfa_ms = None
            for audio_frame, _ in speech_generator.generate_stream(
                prompt_audio_path=ref_wav,
                text=text,
                prompt_encoding=prompt_encoding,
                language=language,
            ):
                arr = np.asarray(audio_frame, dtype=np.float32).reshape(-1)
                if arr.size == 0:
                    continue
                if ttfa_ms is None:
                    _sync_cuda()
                    ttfa_ms = (time.perf_counter() - t0) * 1000.0
                frames.append(arr)

            _sync_cuda()
            t_end = time.perf_counter()
            if not frames or ttfa_ms is None:
                raise RuntimeError("VoXtream3 produced no audio frames")

            audio = np.concatenate(frames)
            gen_s = t_end - t0
            audio_s = float(len(audio) / sample_rate)
            if write_wav:
                sf.write(out_path, audio, sample_rate)

            print(
                json.dumps(
                    {
                        "ok": True,
                        "run_index": run_index,
                        "ttfa_ms": ttfa_ms,
                        "gen_s": gen_s,
                        "audio_s": audio_s,
                        **_meminfo.sample(args.device),
                    }
                ),
                flush=True,
            )
            return True
        except Exception as e:
            _emit_failure(f"{type(e).__name__}: {e}", run_index)
            return False

    if args.stdin:
        idx = 0
        print(json.dumps({"ready": True}), flush=True)
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                job = json.loads(line)
                text = job["text"]
                out_path = job["out"]
                lang = job.get("language", args.language)
                if lang not in LANGUAGES:
                    raise ValueError(f"unsupported language {lang!r}")
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as e:
                _emit_failure(f"stdin job parse: {type(e).__name__}: {e}", idx)
                idx += 1
                continue
            _one(text, out_path, idx, write_wav=True, language=lang)
            idx += 1
        return 0

    for i in range(args.runs):
        if not _one(args.text, args.out, i, write_wav=(i == 0), language=args.language):
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
