"""Kokoro-Turbo runner (Apache 2.0, Kokoro's 28 English voices, no cloning).

Kokoro-82M with its waveform generator (the iSTFTNet half of the decoder)
swapped for a complex-valued ComVo iSTFT vocoder that was trained to reproduce
Kokoro's own audio. Text frontend, duration, pitch and voice packs are
Kokoro's, unchanged, so this row is a vocoder-only twin of `kokoro`: same
venv, same KPipeline, same voice, and the speed delta between the two rows is
the vocoder. Kokoro's generator runs its convolutions at 800 and 4,800
positions per second of audio; this one runs 8 ConvNeXt blocks at 80 frames
per second and upsamples with one inverse FFT per frame.

API (2026-11-30, kokoro==0.9.4): the HF repo ships one file, kokoro_comvo.py,
whose `load(path, device)` returns an ordinary `kokoro.KModel` with
`decoder.generator` replaced. It goes straight into `KPipeline(model=...)`:

    model = kokoro_comvo.load(f"{folder}/model.safetensors", device=device)
    pipe = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", model=model)
    for result in pipe(text, voice="af_heart", speed=1): ...

Weights are pinned with `revision=` to the commit benched (REVISION below);
the card and samples can change on main without the row moving under it.
Only the three files the runner needs are fetched, not the sample wavs.

English only. The vocoder was trained on the 28 English voices (lang codes
"a" and "b"); the other languages' voice packs were never seen, so the runner
refuses a non-English --language instead of falling back to English audio
labelled as another language. --reference is a voice NAME, as for `kokoro`;
the lang code follows the voice prefix (bf_/bm_ -> "b", British).

Seeded per run: Kokoro's harmonic source draws a random initial phase and
noise (istftnet.SineGen), and this vocoder consumes that excitation, so
unseeded reruns differ sample to sample. torch.manual_seed(0) before each run
makes the three runs, and reruns, the same audio. (The `kokoro` runner does
not seed; its audio varies run to run in the same way.)

Non-streaming: KPipeline yields one result per text chunk, so ttfa_ms is the
time to the first chunk's audio, measured the same way as the `kokoro` row.
On a single-sentence prompt that is the whole utterance.
"""

import argparse
import importlib.util
import json
import sys
import time

import _meminfo


REPO_ID = "kirillvh/Kokoro-Turbo"
REVISION = "64dced0fabda0a360439618e6174ab4d4e539cc4"
FILES = ["kokoro_comvo.py", "model.safetensors", "config.json"]
DEFAULT_VOICE = "af_heart"
SEED = 0


def _lang_code(voice):
    """Kokoro picks the G2P from the lang code; bf_/bm_ voices are British."""
    return "b" if voice.startswith("b") else "a"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--text", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--device", default="cpu")
    p.add_argument("--reference", default=None,
                   help="Voice NAME (e.g. 'bf_emma'); one of Kokoro's 28 English voices.")
    p.add_argument("--variant", default=None)        # unused
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--language", default="en")
    p.add_argument("--stdin", action="store_true")
    args = p.parse_args()
    if not args.stdin and (args.text is None or args.out is None):
        print(json.dumps({"ok": False, "run_index": 0,
                          "error": "either --stdin or both --text and --out are required"}))
        return 1
    if args.language != "en":
        print(json.dumps({"ok": False, "run_index": 0,
                          "error": f"English only: the vocoder was trained on Kokoro's English "
                                   f"voices, not {args.language!r}"}))
        return 1

    try:
        from huggingface_hub import snapshot_download
        from kokoro import KPipeline
        import numpy as np
        import soundfile as sf
        import torch

        device = args.device if args.device in ("cpu", "cuda") else "cpu"
        folder = snapshot_download(REPO_ID, revision=REVISION, allow_patterns=FILES)
        spec = importlib.util.spec_from_file_location("kokoro_comvo", f"{folder}/kokoro_comvo.py")
        kokoro_comvo = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(kokoro_comvo)
        model = kokoro_comvo.load(f"{folder}/model.safetensors", device=device)

        voice = args.reference or DEFAULT_VOICE
        pipe = KPipeline(lang_code=_lang_code(voice), repo_id="hexgrad/Kokoro-82M", model=model)
        samplerate = 24000  # Kokoro's fixed output rate; the vocoder keeps it
    except Exception as e:
        print(json.dumps({"ok": False, "run_index": 0,
                          "error": f"load failed: {type(e).__name__}: {e}"}))
        return 1

    def _one(text, out_path, run_index, write_wav):
        try:
            _meminfo.reset_peak(args.device)
            torch.manual_seed(SEED)
            t0 = time.perf_counter()
            first = None
            chunks = []
            for r in pipe(text, voice=voice, speed=1):
                if r.audio is None:
                    continue
                if first is None:
                    first = time.perf_counter()
                arr = r.audio.cpu().numpy() if hasattr(r.audio, "cpu") else np.asarray(r.audio)
                chunks.append(arr)
            t_end = time.perf_counter()

            audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype="float32")
            audio_s = float(len(audio) / samplerate)
            if write_wav:
                sf.write(out_path, audio, samplerate)

            print(json.dumps({
                "ok": True, "run_index": run_index,
                "ttfa_ms": (first - t0) * 1000 if first else None,
                "gen_s": t_end - t0, "audio_s": audio_s,
                **_meminfo.sample(args.device),
            }), flush=True)
            return True
        except Exception as e:
            print(json.dumps({
                "ok": False, "run_index": run_index,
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
