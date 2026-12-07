"""VelvetVoice runner (Apache 2.0 code / CC-BY-4.0 weights, English-only, presets + cloning).

VelvetVoice (`ysharma3501/VelvetVoice`, `YatharthS/VelvetVoice`) is an optimized
inference runtime and bundle over Kyutai's Pocket-TTS v4.0.1 small English
checkpoints (`english_18m_2026-10` / `english_7m_2026-10`, non-`_refl` — verified
byte-for-byte against `kyutai/pocket-tts-without-voice-cloning @a7056f50`),
coupled with LavaSR v2 (`enhancer_v2`, 14.07M Vocos BWE) to upsample native
24 kHz Mimi audio to 48 kHz (spectral merge above 12 kHz).

Two bundle sizes exist on HF (pinned revision below); only `small` (18M) is
registered in `harness.py`:
    small  tts_backbone/velvet_small.pt  42.0M full stack (27.9M Pocket-18M + 14.1M LavaSR)
    mini   tts_backbone/velvet_mini.pt   30.7M full stack (16.6M Pocket-7M  + 14.1M LavaSR)

Pinned upstream commit & HF revision:
    code     ysharma3501/VelvetVoice @ 5207936520146cd2501cfb238fc994652a57f8fc
    weights  YatharthS/VelvetVoice   @ 6f00ac82c9e6035f69c069e7031ad3013116f39a

Engine & options chosen for comparability against `pocket_18m`:
  - Uses `VelvetTTS(bundle=..., codec="48k", flow_gain=1.0, batch_size=1, capacity=capacity)`.
    `capacity` starts at `512` (sufficient for presets and 15 s refs like the house
    reference) and scales up to the next power of two (up to `MAX_CAPACITY = 2048`) when
    a longer `--reference` WAV needs more KV positions (`ceil(dur * 12.5) + 4 + 312 > 512`).
    Reference paths are expanded via `Path(reference).expanduser().resolve()` before
    sizing and loading so home-relative paths (`~/...`) match Velvet's path resolution,
    and references above 90 s or 128 MiB are rejected before decoding/encoding (Mimi's
    200 Hz encoder otherwise allocates unbounded attention memory — empirically ~4.7 GB
    CPU RAM / ~3.9 GB CUDA VRAM at 90 s).
    `flow_gain=1.0` matches the README / CLI / `VelvetTTS` / `tests/performance.json`
    default (pipeline `VelvetVoice` defaults to `1.1`, which scales `cond_embed` away
    from unmodified Pocket-18M). `batch_size=1` explicitly disables `VelvetVoice`'s
    `cuda:0 -> 32` auto-override.
  - Default voice is `"anna"` (one of the 27 bundled Kyutai preset embeddings, matching
    `pocket` / `pocket_18m`). Passing `--reference` clones a wav without needing a
    transcript or HF gated access (bundle carries `mimi.encoder` + `speaker_proj_weight`).
  - Optional 0.3B GGUF LLM text normalizer (`text_normalizer.gguf`) and retrieval-based
    `VoiceLibrary` are deliberately NOT loaded (`auto_normalize=False` is upstream's
    default, and bench prompts are already pre-normalized).

Non-streaming: `VelvetTTS.generate()` returns the complete 48 kHz LavaSR-enhanced
waveform in one call, so `ttfa_ms == gen_s * 1000`. (`VelvetTTS.stream()` bypasses
LavaSR and emits 24 kHz only.)

Determinism: `seed=101` (upstream default) is pinned on every `generate()` call;
consecutive runs are bit-identical (`0.00e+00` max abs diff on CPU and CUDA).
"""

import argparse
import json
import math
import stat
import sys
import time
import wave
from pathlib import Path

import _meminfo


REPO_ID = "YatharthS/VelvetVoice"
REVISION = "6f00ac82c9e6035f69c069e7031ad3013116f39a"

BUNDLES = {
    "small": "tts_backbone/velvet_small.pt",
    "mini": "tts_backbone/velvet_mini.pt",
}
DEFAULT_VARIANT = "small"
DEFAULT_VOICE = "anna"
SEED = 101
BASE_CAPACITY = 512
MAX_CAPACITY = 2048
MAX_REFERENCE_SECONDS = 90.0
MAX_REFERENCE_BYTES = 128 * 1024 * 1024
CHUNK_KV_BUDGET = 312  # 50-tok text chunk + _estimate_max_gen_len(50)=234 + 4 graph steps + margin


def _reference_duration_seconds(ref_path: Path) -> float:
    """Return duration in seconds using soundfile (in-venv) or stdlib wave for WAVs."""
    try:
        import soundfile as sf
    except ImportError:
        sf = None
    if sf is not None:
        try:
            return float(sf.info(str(ref_path)).duration)
        except Exception as e:
            raise ValueError(
                f"Could not read reference audio header ({type(e).__name__}: {e}): {ref_path}"
            ) from e
    if ref_path.suffix.lower() in (".wav", ".wave"):
        try:
            with wave.open(str(ref_path), "rb") as wf:
                rate = wf.getframerate()
                frames = wf.getnframes()
        except Exception as e:
            raise ValueError(
                f"Could not read reference audio header ({type(e).__name__}: {e}): {ref_path}"
            ) from e
        if rate <= 0:
            raise ValueError(f"Reference WAV has invalid sample rate {rate}: {ref_path}")
        return float(frames / rate)
    raise ValueError(
        f"Could not inspect reference audio duration (soundfile unavailable): {ref_path}"
    )


def _resolve_reference(reference: str | None) -> tuple[Path | str, int]:
    """Expand/validate --reference before model load and compute bounded KV capacity."""
    if not reference:
        return DEFAULT_VOICE, BASE_CAPACITY
    raw_path = Path(reference).expanduser()
    if not raw_path.exists():
        raise FileNotFoundError(f"Voice reference not found: {reference}")
    ref_path = raw_path.resolve(strict=True)
    st = ref_path.stat()
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Voice reference is not a regular file: {reference}")
    if st.st_size <= 0:
        raise ValueError(f"Voice reference is empty: {reference}")
    if st.st_size > MAX_REFERENCE_BYTES:
        raise ValueError(
            f"Voice reference too large ({st.st_size} B > {MAX_REFERENCE_BYTES} B): {reference}"
        )
    ref_dur = _reference_duration_seconds(ref_path)
    if not math.isfinite(ref_dur) or ref_dur <= 0:
        raise ValueError(f"Voice reference has invalid duration ({ref_dur!r}s): {reference}")
    if ref_dur > MAX_REFERENCE_SECONDS:
        raise ValueError(
            f"Voice reference too long ({ref_dur:.1f}s > {MAX_REFERENCE_SECONDS:.0f}s max): {reference}"
        )
    est_voice_frames = math.ceil(ref_dur * 12.5) + 4
    needed = est_voice_frames + CHUNK_KV_BUDGET
    if needed > MAX_CAPACITY:
        raise ValueError(
            f"Voice reference exceeds KV capacity budget ({needed} > {MAX_CAPACITY}): {reference}"
        )
    capacity = BASE_CAPACITY if needed <= BASE_CAPACITY else 1 << (needed - 1).bit_length()
    return ref_path, capacity


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--text", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--device", default="cpu")
    p.add_argument("--reference", default=None)
    p.add_argument("--variant", default=None, choices=sorted(BUNDLES),
                   help="small (default, 18M) or mini (7M)")
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--language", default="en")
    p.add_argument("--stdin", action="store_true",
                   help="Interactive mode: read JSON jobs {text, out} from stdin, one per line.")
    args = p.parse_args()
    if not args.stdin and (args.text is None or args.out is None):
        print(json.dumps({"ok": False, "run_index": 0,
                          "error": "either --stdin or both --text and --out are required"}))
        return 1

    if args.language != "en":
        print(json.dumps({"ok": False, "run_index": 0,
                          "error": f"VelvetVoice is English-only, got language={args.language}"}))
        return 1

    if args.device not in ("cpu", "cuda"):
        print(json.dumps({"ok": False, "run_index": 0,
                          "error": f"unsupported device {args.device!r}; expected cpu or cuda"}))
        return 1

    variant = args.variant or DEFAULT_VARIANT

    try:
        voice, capacity = _resolve_reference(args.reference)
        import soundfile as sf
        import torch
        from huggingface_hub import hf_hub_download
        from velvet_tts import VelvetTTS

        bundle_path = hf_hub_download(REPO_ID, BUNDLES[variant], revision=REVISION)
        tts = VelvetTTS(
            bundle=bundle_path,
            device=args.device,
            batch_size=1,
            voice=voice,
            codec="48k",
            flow_gain=1.0,
            capacity=capacity,
        )
        samplerate = int(tts.sample_rate)
    except Exception as e:
        print(json.dumps({"ok": False, "run_index": 0,
                          "error": f"load failed: {type(e).__name__}: {e}"}))
        return 1

    def _one(text, out_path, run_index, write_wav):
        try:
            _meminfo.reset_peak(args.device)
            if args.device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            result = tts.generate(text, seed=SEED)
            if args.device == "cuda":
                torch.cuda.synchronize()
            t_end = time.perf_counter()

            audio = result.audio.numpy()
            gen_s = t_end - t0
            audio_s = float(len(audio) / samplerate)
            if write_wav:
                sf.write(out_path, audio, samplerate)

            # Non-streaming: offline 48 kHz generate() includes LavaSR BWE and returns
            # the whole waveform at once, so ttfa_ms == gen_s * 1000.
            print(json.dumps({
                "ok": True,
                "run_index": run_index,
                "ttfa_ms": gen_s * 1000,
                "gen_s": gen_s,
                "audio_s": audio_s,
                **_meminfo.sample(args.device),
            }), flush=True)
            return True
        except Exception as e:
            print(json.dumps({
                "ok": False,
                "run_index": run_index,
                "error": f"{type(e).__name__}: {e}",
            }), flush=True)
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
            except json.JSONDecodeError as e:
                print(json.dumps({"ok": False, "run_index": idx,
                                  "error": f"json parse: {e}"}), flush=True)
                idx += 1
                continue
            _one(job["text"], job["out"], idx, write_wav=True)
            idx += 1
        return 0

    for i in range(args.runs):
        if not _one(args.text, args.out, i, write_wav=(i == 0)):
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
