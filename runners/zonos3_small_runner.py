"""ZONOS3-Small runner (Zyphra; stock Transformers, with the MoE experts held in system RAM).

61B total / 3.9B active. Upstream's engine needs an 80 GB Hopper card, so this row runs the merged
Transformers model and replaces one module, the routed experts (`_zonos3_small_experts`): Zyphra's
NVFP4 expert file stays packed in pinned RAM behind a GPU cache. Speed is therefore THIS OFFLOAD
PATH, not the model's: upstream reports 3.6 ms per frame on an H100.

What is benched:
  * weights Zyphra/ZONOS3-Small @ 39209811e793187767dc8cd633aee2314c5b44ae (Apache-2.0): dense tensors
            from the Transformers shards (scripts/fetch_zonos3_small.py), experts from
            zonos3/lm_experts_nvfp4.safetensors. NVFP4 is Zyphra's own 4-bit release; their default is
            q8 (59 GB), which does not fit the 62 GB Linux rig, so both rigs run NVFP4.
  * codec   Zyphra/ZAC-1 @ 3acf2d66a636d03881d23115ddf05c20b02ae2d8, 44.1 kHz, 15 frames/s.
  * code    transformers @ fe275240f1d891e3411c1d688cfeb14dab5f3a6e (no release has the model yet).

Settings follow Zyphra's own eval driver (ZTTS2-Eval run_zonos3_small.sh): audio-only clone with no
transcript, seed 0, the shipped sampling defaults (generation_config.json). Text is sent as typed.
Cap: 2048 frames = 136 s.

Voice: none ships with the weights, and without a reference the model invents one per prompt (median
pitch 127 to 388 Hz over prompts 1-5), so the no-reference run clones the house chris_hemsworth_15s
clip and the row is in NO_PRESET_VOICE (cloning board only).

Non-streaming: all codes, then one codec decode, so TTFA == gen_s. The reference is encoded inside
generate(), so a cloned gen_s includes it. The first take of a process fills the expert cache.
"""

import argparse
import contextlib
import inspect
import json
import os
import sys
import time
from pathlib import Path

import _meminfo

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "models" / "zonos3_small"
CACHE_GB = float(os.environ.get("ZONOS3_SMALL_CACHE_GB", "12"))     # same on every rig
DEFAULT_REF = ROOT / "reference" / "chris_hemsworth_15s.wav"
SEED = 0
MAX_REF_SECONDS = 240       # the model card's limit for reference audio


def load():
    # Transformers otherwise fetches unpinned kernel code from the Hub (fla needs Triton, and breaks on
    # Windows without it); the built-in PyTorch paths compute the same thing.
    os.environ["USE_HUB_KERNELS"] = "NO"
    import torch
    from transformers import AutoFeatureExtractor, AutoTokenizer, ZacModel, Zonos3SmallProcessor
    from transformers.models.zonos3_small import modeling_zonos3_small as modeling

    from _zonos3_small_experts import ExpertStore, OffloadedExperts

    experts = WEIGHTS / "zonos3" / "lm_experts_nvfp4.safetensors"
    for f in (WEIGHTS / "model.safetensors", experts, WEIGHTS / "zac1" / "model.safetensors"):
        if not f.exists():
            raise FileNotFoundError(f"{f} missing: run install for `zonos3_small`")

    # Before the model: pinning 33 GB after from_pretrained fails on Windows (cudaErrorAlreadyMapped).
    config = json.loads((WEIGHTS / "config.json").read_text())
    OffloadedExperts.store = ExpertStore(experts, config["num_hidden_layers"], config["num_experts"], CACHE_GB)
    modeling.Zonos3SmallExperts = OffloadedExperts
    model, info = modeling.Zonos3SmallForConditionalGeneration.from_pretrained(
        WEIGHTS, device_map="cuda", output_loading_info=True)
    bad = {k: sorted(info[k])[:5] for k in ("missing_keys", "unexpected_keys", "mismatched_keys") if info.get(k)}
    if bad:
        raise RuntimeError(f"checkpoint does not match the model: {bad}")
    model.eval()

    codec = ZacModel.from_pretrained(WEIGHTS / "zac1", device_map="cpu")
    codec.encoder = None        # only decoding is used; the reference goes through the model's wave encoder
    codec.eval().to("cuda")
    cfg = json.loads((WEIGHTS / "processor_config.json").read_text())
    known = set(inspect.signature(Zonos3SmallProcessor.__init__).parameters) - {"feature_extractor", "audio_tokenizer"}
    processor = Zonos3SmallProcessor(
        AutoTokenizer.from_pretrained(WEIGHTS), AutoFeatureExtractor.from_pretrained(WEIGHTS / "zac1"),
        audio_tokenizer=codec, chat_template=(WEIGHTS / "chat_template.jinja").read_text(encoding="utf-8"),
        **{k: v for k, v in cfg.items() if k in known})
    torch.cuda.empty_cache()
    return model, processor


def check_reference(path):
    """Refuse a reference that is not a plausible voice clip, from its header, before the model loads.

    The sample-rate floor matters most: resampling a file that declares 1 Hz would exhaust memory.
    """
    import soundfile as sf
    if not path.is_file():
        raise ValueError("not a regular file")
    info = sf.info(str(path))
    if not 8000 <= info.samplerate <= 192000 or info.channels > 2:
        raise ValueError(f"{info.samplerate} Hz, {info.channels} channels; need 8-192 kHz, mono or stereo")
    if not 0 < info.frames <= MAX_REF_SECONDS * info.samplerate:
        raise ValueError(f"{info.frames / info.samplerate:.1f} s long; need up to {MAX_REF_SECONDS} s")


def load_reference(path, sampling_rate):
    """Mono float32 numpy at the codec's rate."""
    import soundfile as sf
    import torch
    import torchaudio
    wav, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = torch.from_numpy(wav).mean(dim=1)
    return (torchaudio.functional.resample(mono, sr, sampling_rate) if sr != sampling_rate else mono).numpy()


def synthesize(model, processor, text, reference, seed=SEED):
    """(waveform float32 numpy, sample rate, frames). `reference` is a waveform from load_reference."""
    import torch
    conversation = [{"role": "user", "content": [{"type": "text", "text": text}]}]
    if reference is not None:
        conversation.insert(0, {"role": "system", "content": [
            {"type": "text", "text": "[speaker:1]"}, {"type": "audio", "audio": reference}]})
    torch.manual_seed(seed)
    with torch.inference_mode():
        inputs = processor.apply_chat_template(
            conversation, task="tts", add_generation_prompt=True, tokenize=True, return_dict=True).to(model.device)
        out = model.generate(**inputs, return_dict_in_generate=True)
        audio = processor.decode(out.audio_sequences, out.sequences)[0]
    frames = out.sequences.shape[1] - inputs["input_ids"].shape[1]
    return audio.float().cpu().numpy(), processor.audio_tokenizer.config.sampling_rate, frames


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--text", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--reference", default=None)
    p.add_argument("--variant", default=None)
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--language", default="en")
    p.add_argument("--stdin", action="store_true")
    args = p.parse_args()

    def fail(run_index, error):
        print(json.dumps({"ok": False, "run_index": run_index, "error": error}), flush=True)
        return 1

    if not args.stdin and (args.text is None or args.out is None):
        return fail(0, "either --stdin or both --text and --out are required")
    if args.device != "cuda":
        return fail(0, f"zonos3_small is CUDA-only, got device={args.device}")
    ref_wav = Path(args.reference) if args.reference else DEFAULT_REF
    if not ref_wav.exists():
        return fail(0, f"reference not found: {ref_wav}")
    try:
        check_reference(ref_wav)
    except Exception as e:
        return fail(0, f"reference rejected: {ref_wav}: {type(e).__name__}: {e}")
    try:
        with contextlib.redirect_stdout(sys.stderr):
            import soundfile as sf
            model, processor = load()
            reference = load_reference(ref_wav, processor.feature_extractor.sampling_rate)
    except Exception as e:
        return fail(0, f"load failed: {type(e).__name__}: {e}")

    def one(text, out_path, run_index, write_wav):
        try:
            _meminfo.reset_peak(args.device)
            t0 = time.perf_counter()
            with contextlib.redirect_stdout(sys.stderr):
                wav, sr, _ = synthesize(model, processor, text, reference)
            gen_s = time.perf_counter() - t0
            if len(wav) == 0:
                raise RuntimeError("the model returned no audio")
            if write_wav:
                sf.write(out_path, wav, sr)
            print(json.dumps({"ok": True, "run_index": run_index, "ttfa_ms": gen_s * 1000, "gen_s": gen_s,
                              "audio_s": len(wav) / sr, **_meminfo.sample(args.device)}), flush=True)
            return True
        except Exception as e:
            fail(run_index, f"{type(e).__name__}: {e}")
            return False

    if args.stdin:
        print(json.dumps({"ready": True}), flush=True)
        for idx, line in enumerate(x for x in sys.stdin if x.strip()):
            try:
                job = json.loads(line)
            except json.JSONDecodeError as e:
                fail(idx, f"json parse: {e}")
                continue
            one(job["text"], job["out"], idx, write_wav=True)
        return 0
    for i in range(args.runs):
        if not one(args.text, args.out, i, write_wav=(i == 0)):
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
