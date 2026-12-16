"""Chotu-TTS v0.3 runner (Apache-2.0, 806K params, 0.99 MB int8_all ONNX, English preset, no cloning).

Chotu-TTS v0.3 (KingNish/Chotu-TTS-v0.3) distills Kokoro-82M into a single streaming
ONNX graph (encoder + FiLM XSA decoder + built-in ConvNeXt / 512-FFT COLA vocoder)
emitting 24 kHz mono PCM_16 audio on CPUExecutionProvider.

Pinned checkpoint & provenance:
    repo: KingNish/Chotu-TTS-v0.3
    revision: 1af3810a58e16ab40b0585a3601f8b1fe97d27fd (config.json v0.3.4-s15)
    file: chotu_tts_v0_3_int8_all.onnx (991,390 B; 806,015 params in config.json vs
          792,489 cited in the README; 885,109 tensor elements across 295 ONNX initializers)
    voice: af_heart (voices/af_heart.bin, 896 B / 224 x float32, matched to kokoro/paradee)

Stock settings & empirical choices:
    - threads: intra_op_num_threads=1, inter_op_num_threads=1. On Windows 9950X3D prompt 3,
      single-thread runs ~156x warm vs ~134x at 4 threads and ~111x at ORT default (0),
      matching config.json's single-thread (t1) benchmark and sibling runners (paradee, pivo).
    - G2P: misaki.en.G2P(trf=False, british=False, fallback=espeak.EspeakFallback(british=False),
      unk=""). Chotu's README snippet omits fallback and leaves unk set, which drops OOV
      words on canonical prompts 3 and 4 (LibriSpeech, realtime, pytest, py). Using
      EspeakFallback matches kokoro, paradee, and Chotu's HF Space WASM worker.
    - Downloads pass allow_patterns consistently so HF_HUB_OFFLINE=1 works after caching
      without triggering IncompleteSnapshotError for unrequested files (fp32, int8_mm, demo.mp4).

Streaming: processes phoneme IDs (<BOS>=0 ... <EOS>=0) in chunks of 8 with an 8-token
lookahead, carrying fresh zeroed ONNX state tensors per utterance. TTFA starts before
g2p(text) and stops on the first non-empty yielded audio chunk (~5-9 ms warm on 9950X3D).
``--reference`` is accepted and ignored: Chotu-TTS v0.3 cannot clone.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import _meminfo


REPO_ID = "KingNish/Chotu-TTS-v0.3"
REVISION = "1af3810a58e16ab40b0585a3601f8b1fe97d27fd"
MODEL_FILE = "chotu_tts_v0_3_int8_all.onnx"
VOICE = "af_heart"
SAMPLE_RATE = 24000
VOICE_DIM = 224
CHUNK_SIZE = 8
LOOKAHEAD = 8
FIXED_INPUTS = frozenset({"phoneme_chunk", "voice_vec", "commit_len"})
ALLOW_PATTERNS = (
    MODEL_FILE,
    "vocab.json",
    "config.json",
    f"voices/{VOICE}.bin",
)


def encode_phonemes(ipa: str, vocab: dict[str, int]) -> list[int]:
    """Convert a misaki IPA string into <BOS>=0 ... <EOS>=0 token IDs."""
    return [0, *[vocab[ch] for ch in ipa if ch in vocab], 0]


def init_states(sess) -> tuple[list[str], dict[str, object]]:
    """Allocate fresh zeroed streaming state tensors from ONNX input metadata."""
    import numpy as np

    state_names: list[str] = []
    states: dict[str, object] = {}
    for inp in sess.get_inputs():
        if inp.name in FIXED_INPUTS:
            continue
        shape = [d if isinstance(d, int) else 1 for d in inp.shape]
        dtype = np.int64 if "int64" in inp.type else np.float32
        state_names.append(inp.name)
        states[inp.name] = np.zeros(shape, dtype=dtype)
    return state_names, states


def synthesize_stream(
    sess,
    ids: list[int],
    voice,
    *,
    chunk_size: int = CHUNK_SIZE,
    lookahead: int = LOOKAHEAD,
):
    """Yield 1D float32 audio chunks for ``ids`` using fresh per-call ONNX states."""
    import numpy as np

    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if lookahead < 0:
        raise ValueError(f"lookahead must be non-negative, got {lookahead}")

    state_names, states = init_states(sess)
    pos = 0
    while pos < len(ids):
        commit = min(chunk_size, len(ids) - pos)
        end = min(len(ids), pos + commit + lookahead)
        chunk_ids = np.array([ids[pos:end]], dtype=np.int64)
        out = sess.run(
            None,
            {
                "phoneme_chunk": chunk_ids,
                "voice_vec": voice,
                "commit_len": np.array([commit], dtype=np.int64),
                **states,
            },
        )
        if len(out) != 1 + len(state_names):
            raise RuntimeError(
                f"expected {1 + len(state_names)} ONNX outputs, got {len(out)}"
            )
        yield np.asarray(out[0], dtype=np.float32).reshape(-1)
        states = dict(zip(state_names, out[1:]))
        pos += commit


def _emit_error(run_index: int, message: str) -> None:
    print(json.dumps({"ok": False, "run_index": run_index, "error": message}), flush=True)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--text", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--reference",
        default=None,
        help="Ignored -- Chotu-TTS preset voices cannot clone.",
    )
    p.add_argument("--variant", default=None)
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--language", default="en")
    p.add_argument("--stdin", action="store_true")
    args = p.parse_args(argv)

    if not args.stdin and (args.text is None or args.out is None):
        _emit_error(0, "either --stdin or both --text and --out are required")
        return 1

    if args.language != "en":
        _emit_error(0, f"Chotu-TTS v0.3 is English-only, got language={args.language}")
        return 1
    if args.device != "cpu":
        _emit_error(0, f"Chotu-TTS v0.3 is CPU-only upstream, got device={args.device}")
        return 1

    try:
        import numpy as np
        import onnxruntime as ort
        import soundfile as sf
        from huggingface_hub import snapshot_download
        from misaki import en, espeak

        repo_dir = Path(
            snapshot_download(
                REPO_ID,
                revision=REVISION,
                allow_patterns=list(ALLOW_PATTERNS),
            )
        )
        vocab = json.loads((repo_dir / "vocab.json").read_text(encoding="utf-8"))
        voice_arr = np.fromfile(repo_dir / "voices" / f"{VOICE}.bin", dtype=np.float32)
        if voice_arr.size != VOICE_DIM:
            raise ValueError(
                f"expected {VOICE_DIM} floats in {VOICE}.bin, got {voice_arr.size}"
            )
        voice = voice_arr.reshape(1, VOICE_DIM)

        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        sess = ort.InferenceSession(
            str(repo_dir / MODEL_FILE),
            sess_options=so,
            providers=["CPUExecutionProvider"],
        )
        g2p = en.G2P(
            trf=False,
            british=False,
            fallback=espeak.EspeakFallback(british=False),
            unk="",
        )
    except Exception as e:
        _emit_error(0, f"load failed: {type(e).__name__}: {e}")
        return 1

    def _one(text: str, out_path: str, run_index: int, write_wav: bool) -> bool:
        try:
            _meminfo.reset_peak(args.device)
            t0 = time.perf_counter()
            ipa, _ = g2p(text)
            ids = encode_phonemes(ipa, vocab)

            ttfa: float | None = None
            chunks = []
            for chunk in synthesize_stream(sess, ids, voice):
                if ttfa is None and chunk.size > 0:
                    ttfa = time.perf_counter() - t0
                if chunk.size > 0:
                    chunks.append(chunk)
            t_end = time.perf_counter()

            if not chunks:
                raise RuntimeError("model emitted 0 audio samples")
            audio = np.concatenate(chunks)
            if not np.all(np.isfinite(audio)):
                raise RuntimeError("model emitted non-finite samples")

            audio_s = float(len(audio) / SAMPLE_RATE)
            if write_wav:
                sf.write(out_path, audio, SAMPLE_RATE, subtype="PCM_16")

            print(
                json.dumps(
                    {
                        "ok": True,
                        "run_index": run_index,
                        "ttfa_ms": (ttfa if ttfa is not None else t_end - t0) * 1000.0,
                        "gen_s": t_end - t0,
                        "audio_s": audio_s,
                        **_meminfo.sample(args.device),
                    }
                ),
                flush=True,
            )
            return True
        except Exception as e:
            _emit_error(run_index, f"{type(e).__name__}: {e}")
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
                out = job["out"]
            except (json.JSONDecodeError, KeyError, TypeError) as e:
                _emit_error(idx, f"invalid stdin job: {e}")
                idx += 1
                continue
            _one(text, out, idx, write_wav=True)
            idx += 1
        return 0

    for i in range(args.runs):
        if not _one(args.text, args.out, i, write_wav=(i == 0)):
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
