"""NeuTTS Mini 1 runner (Neuphonic, NeuTTS Open License 1.1, 24 kHz, CPU, presets + cloning).

Its own venv (``neutts==2.0.0``, no torch): the package bundles a native engine (libneutts)
loaded with ctypes. NeuTTS Air/Nano stay on neutts 1.2.1 in ``venvs/neutts``.

    repo: neuphonic/neutts-mini-1 (GATED: accept the terms on the model page with the HF
          account this machine is logged in to, or every cell fails to load with a 403)
    revision: pinned below; files are fetched here and passed as a local folder because
          NeuTTSMini takes no ``revision``.

- CPU only. The engine has no CUDA path. On Apple silicon it can move part of the model to
  the Neural Engine; ``neural_engine="off"`` keeps the ``cpu`` row a CPU row.
- Default lens: the first stock voice of the prompt's language, which is also upstream's own
  default (amelia / camille / lucia). ``--reference`` clones, and needs a sibling .txt.
- Streaming is real: TTFA is the first chunk of ``infer_stream``. Upstream starts the audio at
  the first word, so there is no leading silence to discount. Voice creation happens at load.
- One call speaks at most 30 s. Upstream only *warns* when it cuts audio at that limit; the
  runner turns that into a failed run, so a truncated clip can't publish as a success.
- Seed 2 is pinned from an 8-seed sweep (0-7, prompts 1-4). Default WER ran 0.029-0.088 and
  cloning WER 0.052-0.187; seed 0 garbles cloned prompt 1. Repeat runs are bit-identical.
- The package reports usage by default. It is switched off in the environment and per model.
- The package prints to stdout, which is this runner's JSON channel, so its calls are
  redirected to stderr.
"""

import argparse
import contextlib
import json
import os
import sys
import time
import warnings
from pathlib import Path

import _meminfo

os.environ["NEUTTS_TELEMETRY"] = "0"  # read when the first model opens

REPO_ID = "neuphonic/neutts-mini-1"
REVISION = "0d00c58515ae2063ef41a9781a64005a0bab6ed0"
MODEL_FILES = ("config.json", "neutts-backbone-q8_0.gguf", "neutts-decoder-q8_0.gguf")
ENCODER_FILE = "neutts-voice-encoder-q8_0.gguf"  # cloning only
SPEAKERS = {"en": "amelia", "fr": "camille", "es": "lucia"}
CLONE_NAME = "bench_reference"
SEED = 2  # upstream draws a fresh seed per call; see the docstring for the sweep


def _emit_error(run_index: int, message: str) -> None:
    print(json.dumps({"ok": False, "run_index": run_index, "error": message}), flush=True)


def read_reference(reference: str) -> tuple[Path, str]:
    """The reference wav and its transcript, from the sibling .txt."""
    wav = Path(reference).expanduser()
    txt = wav.with_suffix(".txt")
    for path in (wav, txt):
        if not path.is_file():
            raise FileNotFoundError(f"cloning needs a wav and a sibling .txt; missing {path}")
    transcript = txt.read_text(encoding="utf-8").strip()
    if not transcript:
        raise ValueError(f"empty reference transcript: {txt}")
    return wav, transcript


def collect_stream(stream, t0: float):
    """Drain a chunk stream into (chunks, first-audio time). Raises if upstream cut it short."""
    import numpy as np

    chunks, first = [], None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for chunk in stream:
            chunk = np.asarray(chunk, dtype=np.float32).reshape(-1)
            if chunk.size == 0:
                continue
            if first is None:
                first = time.perf_counter() - t0
            chunks.append(chunk)
    for w in caught:
        if "30 s limit" in str(w.message):
            raise RuntimeError(str(w.message))
        print(f"warning: {w.message}", file=sys.stderr)
    if not chunks:
        raise RuntimeError("model emitted 0 audio samples")
    return chunks, first


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--text", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--device", default="cpu")
    p.add_argument("--reference", default=None)
    p.add_argument("--variant", default=None)
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--language", default="en")
    p.add_argument("--stdin", action="store_true")
    args = p.parse_args(argv)

    if not args.stdin and (args.text is None or args.out is None):
        _emit_error(0, "either --stdin or both --text and --out are required")
        return 1
    if args.device != "cpu":
        _emit_error(0, f"NeuTTS Mini 1 is CPU-only here, got device={args.device}")
        return 1
    if args.language not in SPEAKERS:
        _emit_error(0, f"no pinned voice for language={args.language!r}")
        return 1

    try:
        import numpy as np
        import soundfile as sf

        reference = read_reference(args.reference) if args.reference else None
        with contextlib.redirect_stdout(sys.stderr):
            from huggingface_hub import snapshot_download
            from neutts import NeuTTSMini

            files = [*MODEL_FILES, *([ENCODER_FILE] if reference else [])]
            folder = snapshot_download(REPO_ID, revision=REVISION, allow_patterns=files)
            tts = NeuTTSMini(
                folder,
                language=args.language,
                seed=SEED,
                neural_engine="off",
                watermark=False,
                telemetry=False,
            )
            if reference:
                speaker = CLONE_NAME
                # The house reference is English whatever language the prompt is in.
                tts.add_voice(speaker, str(reference[0]), reference[1], language="en")
            else:
                speaker = SPEAKERS[args.language]
    except Exception as e:
        _emit_error(0, f"load failed: {type(e).__name__}: {e}")
        return 1

    def _one(text: str, out_path: str, run_index: int, write_wav: bool) -> bool:
        try:
            _meminfo.reset_peak(args.device)
            with contextlib.redirect_stdout(sys.stderr):
                t0 = time.perf_counter()
                chunks, ttfa = collect_stream(tts.infer_stream(text, speaker=speaker), t0)
                gen_s = time.perf_counter() - t0

            audio = np.concatenate(chunks)
            if not np.all(np.isfinite(audio)):
                raise RuntimeError("model emitted non-finite samples")
            if write_wav:
                sf.write(out_path, audio, tts.sample_rate, subtype="PCM_16")
            print(json.dumps({
                "ok": True, "run_index": run_index,
                "ttfa_ms": ttfa * 1000.0, "gen_s": gen_s,
                "audio_s": len(audio) / tts.sample_rate,
                **_meminfo.sample(args.device),
            }), flush=True)
            return True
        except Exception as e:
            _emit_error(run_index, f"{type(e).__name__}: {e}")
            return False

    if args.stdin:
        print(json.dumps({"ready": True}), flush=True)
        idx = 0
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                job = json.loads(line)
                text, out = job["text"], job["out"]
            except (json.JSONDecodeError, KeyError, TypeError) as e:
                _emit_error(idx, f"invalid stdin job: {e}")
            else:
                _one(text, out, idx, write_wav=True)
            idx += 1
        return 0

    for i in range(args.runs):
        if not _one(args.text, args.out, i, write_wav=(i == 0)):
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
