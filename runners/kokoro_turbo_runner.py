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

The model code is Python fetched from the Hub, so it is checked against a size
and SHA-256 recorded here (CODE_SIZE, CODE_SHA256) before it runs:
huggingface_hub does not verify a small file's contents on download, and the
bench should not run code it has not pinned. At most CODE_SIZE + 1 bytes are
read, so an oversized substitute costs no memory, and the module is built from
those same verified bytes rather than by re-reading the file. A mismatch fails
the cell without executing anything. The weights need no such check;
safetensors holds tensors only.

English only. The vocoder was trained on the 28 English voices (lang codes
"a" and "b", VOICES below); the other languages' voice packs were never seen,
so the runner refuses a non-English --language, and any --reference outside
VOICES, instead of producing audio for a voice it was not trained on.
--reference is a voice NAME, as for `kokoro`; the lang code follows the voice
prefix (bf_/bm_ -> "b", British). Devices are cpu and cuda; anything else
(mps) is refused rather than silently run on the CPU.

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
import hashlib
import json
import sys
import time
import types

import _meminfo


REPO_ID = "kirillvh/Kokoro-Turbo"
REVISION = "64dced0fabda0a360439618e6174ab4d4e539cc4"
CODE_SIZE = 10582  # bytes of kokoro_comvo.py at REVISION
CODE_SHA256 = "6f732b8bf11c844bc4aeb29187e77d0f18d7ccbae1b430ee624f23f25f8b309f"  # kokoro_comvo.py at REVISION
FILES = ["kokoro_comvo.py", "model.safetensors", "config.json"]
DEVICES = ("cpu", "cuda")
VOICES = frozenset({
    "af_alloy", "af_aoede", "af_bella", "af_heart", "af_jessica", "af_kore", "af_nicole",
    "af_nova", "af_river", "af_sarah", "af_sky",
    "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam", "am_michael", "am_onyx",
    "am_puck", "am_santa",
    "bf_alice", "bf_emma", "bf_isabella", "bf_lily",
    "bm_daniel", "bm_fable", "bm_george", "bm_lewis",
})  # the 28 English voices the vocoder was trained on (config.json "voices")
DEFAULT_VOICE = "af_heart"
SEED = 0


def _pinned_module(path):
    """kokoro_comvo as a module, built only from bytes that match the pin.

    Reads at most CODE_SIZE + 1 bytes, so memory stays bounded whatever the
    file holds, and executes exactly the bytes that were hashed.
    """
    with open(path, "rb") as f:
        data = f.read(CODE_SIZE + 1)
    if len(data) != CODE_SIZE:
        raise RuntimeError(f"kokoro_comvo.py is not {CODE_SIZE} bytes; not importing it")
    digest = hashlib.sha256(data).hexdigest()
    if digest != CODE_SHA256:
        raise RuntimeError(f"kokoro_comvo.py has SHA-256 {digest}, expected {CODE_SHA256}; not importing it")
    module = types.ModuleType("kokoro_comvo")
    module.__file__ = path
    sys.modules["kokoro_comvo"] = module
    exec(compile(data, path, "exec"), module.__dict__)
    return module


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
    if args.device not in DEVICES:
        print(json.dumps({"ok": False, "run_index": 0,
                          "error": f"unsupported device {args.device!r}: runs on {', '.join(DEVICES)}"}))
        return 1
    # Only an omitted --reference means the default; an explicit value, even
    # an empty one, has to be one of VOICES.
    voice = DEFAULT_VOICE if args.reference is None else args.reference
    if voice not in VOICES:
        print(json.dumps({"ok": False, "run_index": 0,
                          "error": f"voice {voice!r} is not one of the 28 English voices the "
                                   f"vocoder was trained on"}))
        return 1

    try:
        from huggingface_hub import snapshot_download
        from kokoro import KPipeline
        import numpy as np
        import soundfile as sf
        import torch

        device = args.device
        folder = snapshot_download(REPO_ID, revision=REVISION, allow_patterns=FILES)
        kokoro_comvo = _pinned_module(f"{folder}/kokoro_comvo.py")
        model = kokoro_comvo.load(f"{folder}/model.safetensors", device=device)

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
