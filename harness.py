"""Shared model registry + subprocess plumbing for bench.py and compare.py.

A "cell" is one (model, device) pair that's actually runnable on this machine
(venv installed AND device supported by the runner AND torch reports the
device as available). Each cell call spawns the runner subprocess once,
reads JSON-line results from stdout, and returns one dict per run.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path


REPO = Path(__file__).resolve().parent


# (name, venv_dir, runner_relpath, langs, devices, variant, can_clone)
# langs: the set of BENCH PROMPT languages this model actually synthesizes, i.e.
#        which canonical prompts it runs. Every model speaks English, so the set
#        always contains "en"; anything beyond that must be backed by the
#        installed runner (a real per-language checkpoint / voice / lang code),
#        not by the model card's marketing copy. This is NOT report.MODEL_LANGS
#        — that's the human-facing README coverage cell, and a model can be
#        genuinely multilingual (zh+en, en+ja) while speaking no bench language
#        but English. Replaced a `multilingual: bool` that could only ever mean
#        "runs prompt 5 (French)"; see docs/known-issues.md.
# can_clone: True  = accepts user-supplied reference wav at inference (zero-shot)
#            False = predefined voice list only (Kokoro, KittenTTS, Piper)
#            "gated" = cloning works but requires HF accept-terms login
MODELS = [
    # Zero-shot voice cloning candidates
    ("pocket",      "pocket",     "runners/pocket_runner.py",     {"en", "fr", "es"}, ["cpu"],                None,   "gated"),
    ("pocket_18m",  "pocket",     "runners/pocket_runner.py",     {"en"},        ["cpu"],                "18m",   "gated"),
    ("velvet_small","velvet",     "runners/velvet_runner.py",     {"en"},        ["cpu", "cuda"],        "small", True),
    ("neutts_air",  "neutts",     "runners/neutts_runner.py",     {"en"},        ["cpu", "cuda", "mps"], "air",  True),
    ("neutts_nano", "neutts",     "runners/neutts_runner.py",     {"en", "fr", "es"}, ["cpu", "cuda", "mps"], "nano", True),
    # NeuTTS Mini 1: own torch-free venv and native CPU engine; stock voices + cloning. Gated repo.
    ("neutts_mini", "neutts_mini", "runners/neutts_mini_runner.py", {"en", "fr", "es"}, ["cpu"], None, "gated"),
    ("luxtts",      "luxtts",     "runners/luxtts_runner.py",     {"en"},        ["cpu", "cuda", "mps"], None,   True),
    ("chatterbox",       "chatterbox", "runners/chatterbox_runner.py", {"en"},        ["cpu", "cuda", "mps"], None,    True),
    ("chatterbox_turbo", "chatterbox", "runners/chatterbox_runner.py", {"en"},        ["cpu", "cuda", "mps"], "turbo", True),
    ("f5tts",       "f5tts",      "runners/f5tts_runner.py",      {"en"},        ["cpu", "cuda", "mps"], None,   True),
    ("coqui",       "coqui",      "runners/coqui_runner.py",      {"en", "fr", "es"}, ["cpu", "cuda", "mps"], None,   True),
    ("omnivoice",   "omnivoice",  "runners/omnivoice_runner.py",  {"en", "fr"},  ["cpu", "cuda", "mps"], None,   True),
    # reverb: Software Mansion's pruned/distilled OmniVoice (297M); 16 per-language presets + cloning.
    ("reverb",      "reverb",     "runners/reverb_runner.py",     {"en", "fr", "es"}, ["cpu", "cuda"],   None,   True),
    # TontaubeV1.1-int4 (craitech, Tontaube Community License 1.0): 4-bit GPTQ release on the
    # server's "lite" backend, called in-process (same coroutine as /predict). LINUX-ONLY:
    # upstream does not support native Windows. Bundled per-language reference voices
    # (en Marcus / fr Adam / es Fernando) + zero-shot cloning -> _PRESET_AND_CLONE.
    # CUDA output 48 kHz (MossFormer2 SR on, upstream GPU default); CPU 24 kHz (off).
    ("tontaube",    "tontaube",   "runners/tontaube_runner.py",   {"en", "fr", "es"}, ["cpu", "cuda"],   None,   True),
    ("zipvoice",    "zipvoice",   "runners/zipvoice_runner.py",   {"en", "fr"},  ["cpu", "cuda", "mps"], None,   True),
    ("voxcpm",      "voxcpm",     "runners/voxcpm_runner.py",     {"en", "fr"},  ["cpu", "cuda"],        None,   True),
    # base qwentts: cloning disabled — long prompts blow the 600s cell timeout, but
    # NOT because the sampler is slow (throughput is a steady ~0.5x RTFx). Decode
    # intermittently fails to emit EOS and runs away to max_new_tokens; the tell is
    # audio_s, not gen_s. See docs/known-issues.md. qwentts_fast (CUDA-graph, which
    # masks it via non_streaming_mode=True) handles cloning instead. Base also has no
    # model-native preset voice, so it is in NO_PRESET_VOICE → cloning board only.
    ("qwentts",      "qwentts",      "runners/qwentts_runner.py",      {"en", "fr", "es"}, ["cpu", "cuda"],  "base", False),
    # qwentts_06b: same treatment as the 1.7B Base above — reference-only (no preset
    # voice → NO_PRESET_VOICE, cloning board) with the cloning LENS disabled by the
    # decode runaway. Its default-lens run clones the house Chris reference.
    ("qwentts_06b",  "qwentts",      "runners/qwentts_runner.py",      {"en", "fr", "es"}, ["cpu", "cuda"],  "base_06b", False),
    ("qwentts_fast", "qwentts_fast", "runners/qwentts_fast_runner.py", {"en", "fr", "es"}, ["cuda"],         "base", True),
    # Sopro V2 Turbo: one checkpoint with separate offline and causal-streaming
    # vocoders. Pure zero-shot cloning (wav only, no transcript), so both rows are
    # reference-only and must stay in publish.py / arena NO_PRESET_VOICE.
    ("sopro",           "sopro", "runners/sopro_runner.py", {"en", "fr"}, ["cpu", "cuda"], "offline",   True),
    ("sopro_streaming", "sopro", "runners/sopro_runner.py", {"en", "fr"}, ["cpu", "cuda"], "streaming", True),
    # Audio8 TTS Preview 0.6B (Apache-2.0): DualAR, credited to Fish Audio S2 Pro — a
    # 24-layer slow AR emits one semantic token per frame, a 4-layer fast AR fills that
    # frame's 10 codebooks. Bundled 44.1 kHz codec (no second checkpoint). 11 languages
    # incl. French, so the FR prompt runs. Does BOTH `<|speaker:N|>` preset voices AND
    # zero-shot wav cloning -> both slugs are in publish.py _PRESET_AND_CLONE and fill
    # both lenses. Same venv + runner; --variant picks the ENGINE, not the weights:
    #   base      = stock transformers eager       (~0.7x RTFx on the 5090)
    #   audio8_fast = ScrappyLabs fast_arktts static-shape rewrite + torch.compile
    #                 max-autotune on the SAME checkpoint (~15x RTFx — a ~21x engine
    #                 win, not a model difference; that's the point of the pairing).
    # fastpath is CUDA-only: it needs Triton, which on Windows means the
    # `triton-windows` wheel (PyPI `triton` is Linux-only). First compile is ~370s but
    # inductor caches to disk, so later runs load in ~50s. See docs/known-issues.md.
    ("audio8",      "audio8", "runners/audio8_runner.py", {"en", "fr", "es"}, ["cpu", "cuda"], "base",     True),
    ("audio8_fast", "audio8", "runners/audio8_runner.py", {"en", "fr", "es"}, ["cuda"],        "fastpath", True),
    # Audio8 TTS Preview 0.1B: a genuinely DIFFERENT, smaller checkpoint sharing the
    # venv + runner -- not another engine over the 0.6B weights. Its slow AR is a
    # Falcon-H1 hybrid (attention + Mamba) where the 0.6B's is plain attention, so the
    # pairing is size+architecture, not engine. Real <|speaker:N|> presets AND wav
    # cloning -> _PRESET_AND_CLONE, both lenses. 11 languages incl. French.
    # NOTE: without mamba-ssm/causal-conv1d (no Windows wheels) transformers runs the
    # naive Mamba path, so the speed row understates the model -- see known-issues.
    ("audio8_01b",  "audio8", "runners/audio8_runner.py", {"en", "fr", "es"}, ["cpu", "cuda"], "base_01b", True),
    # Audio8 TTS Realistic 0.6B: a WEIGHTS-ONLY fine-tune of the Preview 0.6B --
    # identical modeling code, byte-identical codec, same 601,159,424 params -- so
    # `audio8` vs `audio8_realistic` is the same engine on different weights. Real
    # <|speaker:N|> preset (verified: ~165 Hz, 1.6 st spread across en prompts vs
    # Chris's 87 Hz) AND wav cloning -> _PRESET_AND_CLONE, both lenses.
    ("audio8_realistic", "audio8", "runners/audio8_runner.py", {"en", "fr", "es"}, ["cpu", "cuda"], "realistic", True),
    ("indextts",    "indextts",   "runners/indextts_runner.py",   {"en"},        ["cpu", "cuda"],        None,   True),
    # IndexTTS-2.5: own venv (upstream moved to numpy 2 / torch 2.8; sharing would
    # change the live 2.0 row's code). zh/en/ja/es/ar, NO French -- the runner refuses
    # fr because an unknown lang code silently maps to the "common" token.
    ("indextts25",  "indextts25", "runners/indextts25_runner.py", {"en", "es"},  ["cpu", "cuda"],        None,   True),
    # Ming-3.0-tts-0.5B (inclusionAI): built-in English preset (US_James) for the
    # default lens + transcript-conditioned cloning. 7 langs; fr/es via the
    # multilingual path. CUDA only (~1x realtime on the 5090; CPU untested).
    ("ming",        "ming",       "runners/ming_runner.py",       {"en", "fr", "es"}, ["cuda"],     "0.5b", True),
    # Ming-3.0-tts-tiny: 7.9B-A1.3B MoE, Linux-only venv (cu118 torch + fla-core), ~17.5 GB VRAM.
    ("ming_tiny",   "ming_tiny",  "runners/ming_runner.py",       {"en", "fr", "es"}, ["cuda"],     "tiny", True),
    # S2-Pro is 80+ languages (card: tier-1 ja/en/zh, tier-2 incl. fr) and the runner
    # is text-driven — it ignores --language and detects from the text — so the FR
    # canonical prompt just works. Was wrongly False until 2026-08-15 (issue #8), which
    # skipped prompt 5 entirely; its FR clip needs a Linux-3090 bench.
    ("fish_s2",     "fish_s2",    "runners/fish_s2_runner.py",    {"en", "fr"},  ["cuda"],               None,   True),
    # Fish Audio Drama 3 (35.9B MoE, 3B active) via the third-party ComfyUI-Drama3 port:
    # experts in system RAM + 16 GB GPU expert cache, so it fits 32/24 GB cards. Every
    # number measures the port, not Fish's server. en/fr/es heard by ear 2026-10-15.
    ("drama3",      "drama3",     "runners/drama3_runner.py",     {"en", "fr", "es"}, ["cuda"],          None,   True),
    ("metavoice",   "metavoice",  "runners/metavoice_runner.py",  {"en"},        ["cuda"],               None,   True),
    ("step_editx",  "step_editx", "runners/step_editx_runner.py", {"en"},        ["cuda"],               None,   True),
    ("sesame",      "sesame",     "runners/sesame_runner.py",     {"en"},        ["cpu", "cuda"],        None,   "gated"),
    ("mars5",       "mars5",      "runners/mars5_runner.py",      {"en"},        ["cpu", "cuda"],        None,   True),
    ("dia",         "dia",        "runners/dia_runner.py",        {"en"},        ["cuda"],               None,   True),
    ("fish_15",     "fish",       "runners/fish_runner.py",       {"en", "fr"},  ["cpu", "cuda", "mps"], None,   True),
    # Predefined-voice-only (no cloning)
    ("qwentts_06b_custom", "qwentts", "runners/qwentts_runner.py", {"en", "fr"}, ["cpu", "cuda"], "custom_06b", False),
    ("kokoro",      "kokoro",     "runners/kokoro_runner.py",     {"en", "fr", "es"}, ["cpu", "cuda", "mps"], None,   False),
    # kokoro_mlx: same Kokoro-82M weights + voices, but generation runs on Apple's
    # MLX (mlx-audio) instead of PyTorch-MPS. Apple-Silicon-only (mlx has no
    # CUDA/CPU-rig wheel) -> devices=["mps"]; the torch-free venv passes detect_mps
    # via MLX's Metal probe. Speed-only twin of `kokoro` (identical audio) — see
    # SPEED_ONLY in publish.py. MPS still wins; docs/known-issues.md has the numbers.
    ("kokoro_mlx",  "kokoro_mlx", "runners/kokoro_mlx_runner.py", {"en", "fr", "es"}, ["mps"],                None,   False),
    # kokoro_turbo: Kokoro-82M with its generator swapped for a complex-valued ComVo iSTFT
    # vocoder trained to reproduce Kokoro's audio. Shares the kokoro venv and KPipeline;
    # the frontend is Kokoro's, so the speed delta against `kokoro` is the vocoder.
    # English voices only (the vocoder never saw the other languages' packs).
    ("kokoro_turbo", "kokoro",    "runners/kokoro_turbo_runner.py", {"en"},          ["cpu", "cuda"],        None,   False),
    ("kittentts",   "kittentts",  "runners/kittentts_runner.py",  {"en"},        ["cpu"],                None,   False),
    ("kittentts08", "kittentts08", "runners/kittentts08_runner.py", {"en"},     ["cpu"],                None,   False),
    # KittenTTS 2: one 1.7B ternary LM through two engines (see the runner). torch =
    # the kittenml package, presets + cloning (_PRESET_AND_CLONE); cpp = KittenML's
    # llama.cpp fork, CPU-only and presets-only (raw-audio cloning not implemented),
    # so it is default-lens only. fr/es come from the model's own French/Spanish voices.
    ("kittentts2",     "kittentts2",     "runners/kittentts2_runner.py", {"en", "fr", "es"}, ["cpu", "cuda"], "torch", True),
    ("kittentts2_cpp", "kittentts2_cpp", "runners/kittentts2_runner.py", {"en", "fr", "es"}, ["cpu"],         "cpp",   False),
    ("piper",       "piper",      "runners/piper_runner.py",      {"en", "fr", "es"}, ["cpu", "cuda"],        None,   False),
    ("sanotts_amy",        "sanotts", "runners/sanotts_runner.py", {"en"},        ["cpu"], "amy",        False),
    ("sanotts_heart_nano", "sanotts", "runners/sanotts_runner.py", {"en"},        ["cpu"], "heart-nano", False),
    # Scylla's Band v3 (release v3-20261104): LiteRT on CPU (no torch); fourteen
    # predefined voices, no wav cloning -> can_clone=False, default lens only. English
    # (each voice in its own dialect) + es/it/fr/de/vi -> langs={"en", "fr", "es"}.
    # ~131M core params + 30M neural G2P, 24 kHz.
    ("scyllasband", "scyllasband","runners/scyllasband_runner.py", {"en", "fr", "es"}, ["cpu"],              None,   False),
    # Inflect v2 (Apache-2.0): complete text-to-waveform VITS — the 24 kHz decoder is
    # inside the parameter count, no external vocoder. One fixed English voice, no wav
    # cloning -> can_clone=False, default lens only. English-only -> langs={"en"},
    # FR prompt skipped. Both variants share the venv + runner; variant picks the
    # checkpoint dir under venvs/inflect/src/.
    ("inflect_nano",  "inflect", "runners/inflect_runner.py", {"en"},        ["cpu", "cuda"], "nano",  False),
    ("inflect_micro", "inflect", "runners/inflect_runner.py", {"en"},        ["cpu", "cuda"], "micro", False),
    # SteerTTS (code MIT / weights CC BY-NC 4.0): 2,825 built-in voices AND zero-shot
    # cloning -> can_clone=True, in publish._PRESET_AND_CLONE (fills both lenses).
    # English-only. Same weights, variant toggles the flow refiner: `steertts` is the
    # upstream default (refiner on, 40.8M), `steertts_noflow` the 23.1M real-time-CPU mode.
    ("steertts",        "steertts", "runners/steertts_runner.py", {"en"},  ["cpu", "cuda"], "flow",   True),
    ("steertts_noflow", "steertts", "runners/steertts_runner.py", {"en"},  ["cpu", "cuda"], "noflow", True),
    # Vaniq-Edge (MIT): the same compressed-VITS class as Inflect but an independent
    # training (128/128/384, 4 enc layers, and a STOCHASTIC duration predictor where
    # Inflect's is deterministic). One fixed English voice, no wav cloning ->
    # can_clone=False, default lens only. English-only -> langs={"en"}.
    ("vaniq",         "vaniq",   "runners/vaniq_runner.py",   {"en"},        ["cpu", "cuda"], None,    False),
    # SupraTTS-0.1-Beta (MIT): Glow-TTS + stochastic duration predictor + HiFi-GAN v1,
    # trained on LJSpeech in coqui-tts. One fixed English voice, no wav cloning ->
    # can_clone=False, default lens only. English-only -> langs={"en"}. Needs an
    # espeak-ng executable (portable copy under venvs/supratts/espeak-ng on Windows).
    ("supratts",      "supratts", "runners/supratts_runner.py", {"en"},      ["cpu", "cuda"], None,    False),
    # Phonon (Gradium): Pocket-TTS derivative on the Rust `xn` runtime via the `ptts`
    # wheel. Checkpoint default voice only — cloning is Gradium's hosted API, so
    # can_clone=False, default lens only. The PyPI wheel is CPU-only; the cuda cell only
    # builds where install.sh compiled ptts with --features cuda (see PTTS_CUDA below).
    ("phonon_31m",    "ptts",    "runners/phonon_runner.py",  {"en"},        ["cpu", "cuda"], "31m",   False),
    # 40m: one gated checkpoint per language (phonon-40m-{en,fr,es}), not the multilingual one.
    ("phonon_40m",    "ptts",    "runners/phonon_runner.py",  {"en", "fr", "es"}, ["cpu", "cuda"], "40m", False),
    # AuroraTTS-100K: 95.6K params, harmonic+noise DSP instead of a vocoder; one
    # LJSpeech voice, no cloning. Pinned remote code (see the runner).
    ("auroratts",     "auroratts", "runners/auroratts_runner.py", {"en"},     ["cpu", "cuda"], None,    False),
    # tiny-voca: 4.5M params, source-filter synth instead of a vocoder, own phonemizer
    # (dizione). Two presets, pinned to F2; no cloning.
    ("tinyvoca",      "tinyvoca",  "runners/tinyvoca_runner.py",  {"en"},     ["cpu", "cuda"], None,    False),
    # LinnetTTS (VoxRT): 41.4M flow LM + Vocos decoder, Rust runtime, CPU-only. Built-in
    # voice f1; the voice encoder is unreleased (cloning is licence-reserved).
    ("linnet",        "linnet",    "runners/linnet_runner.py",    {"en"},     ["cpu"],         None,    False),
    # Flock Speech (ONNX Runtime CPU, no torch): 11.4M flow-matching acoustic model + 13.5M
    # Vocos per voice. Junco = LJSpeech reading voice; Goldfinch = conversational with
    # [laugh]/[breath] tags. Single-speaker, no cloning.
    ("flock_junco",     "flockspeech", "runners/flockspeech_runner.py", {"en"}, ["cpu"], "junco",     False),
    ("flock_goldfinch", "flockspeech", "runners/flockspeech_runner.py", {"en"}, ["cpu"], "goldfinch", False),
    # Paradee-8M v1.3 (Apache-2.0): Kokoro-82M distilled to 7.88M, one int8 ONNX graph,
    # CPUExecutionProvider only. Eight Kokoro voices; the voice sets the language, so the
    # runner uses af_heart / ff_siwis / em_alex for en / fr / es. No cloning.
    ("paradee",       "paradee",   "runners/paradee_runner.py",   {"en", "fr", "es"}, ["cpu"],   None,    False),
    # PiVo-1.4M (Empero): 585K acoustic + 817K FARGAN vocoder, NumPy + ONNX Runtime CPU.
    # Voice Pi. CMU-dict-only frontend errors on OOV words (prompts 3 + 4) -- published as failures.
    ("pivo",          "pivo",      "runners/pivo_runner.py",      {"en"},     ["cpu"],         None,    False),
    # Chotu-TTS v0.3 (Apache-2.0): Kokoro-82M distilled to 806K params (0.99 MB int8_all ONNX),
    # CPUExecutionProvider only, built-in ConvNeXt + 512-FFT COLA vocoder (24 kHz), streaming
    # chunk=8/lookahead=8. 8 Kokoro English voices (runner uses af_heart); no cloning.
    ("chotu",         "chotu",     "runners/chotu_runner.py",     {"en"},     ["cpu"],         None,    False),
    # Underdog Woof (ConwayResearch): 38.2M, pure-numpy runtime, CPU-only. Built-in voice
    # juno (upstream default); no voice encoder, so no cloning.
    ("woof",          "woof",      "runners/woof_runner.py",      {"en"},     ["cpu"],         None,    False),
    # ribt: Rust CLI (cargo-built per backend), Kokoro af_heart distill; ref encoder clones partway
    ("ribt",          "ribt",      "runners/ribt_runner.py",      {"en"},     ["cpu", "cuda"], None,    True),
    # Hojo-TTS-Light (ONNX Runtime, no torch): 40M = 15 preset voices, no cloning;
    # 80M = cloning only (no preset; the no-reference run clones the house ref).
    ("hojo_40m",      "hojo",      "runners/hojo_runner.py",      {"en"},     ["cpu", "cuda"], "40m",   False),
    ("hojo_80m",      "hojo",      "runners/hojo_runner.py",      {"en"},     ["cpu", "cuda"], "80m",   True),
    ("vibevoice",      "vibevoice",  "runners/vibevoice_runner.py",  {"en"},        ["cpu", "cuda", "mps"], None,    False),
    ("vibevoice_15b",  "vibevoice",  "runners/vibevoice_runner.py",  {"en"},        ["cpu", "cuda", "mps"], "1.5b", False),
    ("vibevoice_7b",   "vibevoice",  "runners/vibevoice_runner.py",  {"en"},        ["cuda"],               "7b",   True),
    ("magpie",      "magpie",     "runners/magpie_runner.py",     {"en", "fr"},  ["cpu", "cuda"],        None,   False),
    ("soprano",     "soprano",    "runners/soprano_runner.py",    {"en"},        ["cpu", "cuda", "mps"], None,   False),
    ("moss_tts_nano", "moss_tts_nano", "runners/moss_tts_nano_runner.py", {"en", "fr"},  ["cpu", "cuda", "mps"], None, True),
    # MOSS-TTS: both checkpoints kept (1.0 still wins on some material by ear).
    # Same venv + runner; variant picks the HF checkpoint. v1.5 also gets a
    # per-prompt language tag (see the runner). Both are pure-cloning (no preset
    # voice) → both must be in publish.py / vote.py NO_PRESET_VOICE.
    ("moss_tts",      "moss_tts",      "runners/moss_tts_runner.py",      {"en", "fr"},  ["cuda"],               "v1.0", True),
    ("moss_tts_v15",  "moss_tts",      "runners/moss_tts_runner.py",      {"en", "fr"},  ["cuda"],               "v1.5", True),
    ("supertonic",  "supertonic", "runners/supertonic_runner.py", {"en", "fr", "es"}, ["cpu"],                None,   False),
    ("maya1",       "maya1",      "runners/maya1_runner.py",      {"en"},        ["cpu", "cuda", "mps"], None,   False),
    ("styletts2",   "styletts2",  "runners/styletts2_runner.py",  {"en"},        ["cpu", "cuda", "mps"], None,   True),
    ("zonos",       "zonos",      "runners/zonos_runner.py",      {"en", "fr"},  ["cpu", "cuda"],        None,   True),
    # Zonos2 (Zyphra, Apache-2.0): successor to zonos v0.1 — sparse MoE (~900M active /
    # 8B total), byte-level text -> 9-codebook AR transformer -> DAC @ 44.1 kHz, zero-shot
    # cloning. CUDA-only (compiled CUDA kernels in python/zonos2/kernel/csrc; no CPU/MPS),
    # so Linux-3090 only. Vendored NeMo normalizer covers en/de/zh but no fr -> langs
    # =False (FR prompt skipped). Pure cloner -> NO_PRESET_VOICE.
    ("zonos2",      "zonos2",     "runners/zonos2_runner.py",     {"en"},        ["cuda"],               None,   True),
    # ZONOS3-Mini (Zyphra): Zyphra's C++/ggml runtime (zonos3-server, Q4/Q8 PTQ backbone,
    # keep2 decoder), built per backend into venvs/zonos3/bin-{cpu,cuda}. 27 shipped preset
    # voices (per-language: Wyatt/Gaspard/Rodrigo) + zero-shot cloning, both in the server's
    # default raw-reference mode. Cross-lingual cloning (English house ref on p5/p6) is
    # fragile; see the runner docstring.
    ("zonos3_mini", "zonos3",     "runners/zonos3_mini_runner.py", {"en", "fr", "es"}, ["cpu", "cuda"],     None,   True),
    # ZONOS3-Small (Zyphra): 61B MoE / 3.9B active, stock Transformers with Zyphra's NVFP4 experts
    # held in system RAM (upstream's engine needs an 80 GB Hopper card). CUDA-only. No preset voice.
    ("zonos3_small", "zonos3_small", "runners/zonos3_small_runner.py", {"en", "fr", "es"}, ["cuda"],         None,   True),
    ("openvoice",   "openvoice",  "runners/openvoice_runner.py",  {"en", "fr", "es"}, ["cpu", "cuda", "mps"], None,   True),
    # Voxtral: mps/cpu -> MLX (preset-voice only on Apple Silicon); cuda -> vllm-omni.
    # can_clone=True is for the cross-rig cuda path; the MLX runner fails a
    # --reference cell cleanly rather than mislabeling default-voice audio.
    ("voxtral",     "voxtral",    "runners/voxtral_runner.py",    {"en", "fr", "es"}, ["cpu", "cuda", "mps"], None,   True),
    # Echo-TTS (Jordan Darefsky): DiT flow-matching + Fish S1-DAC autoencoder, 44.1kHz,
    # zero-shot cloning. CUDA-only (40-step diffusion over a 2B-class DiT; torchcodec
    # decode path). English. Weights+outputs CC-BY-NC-SA-4.0 (same NC class as fish_*).
    ("echo",        "echo",       "runners/echo_runner.py",       {"en"},        ["cuda"],               None,   True),
    # en+zh only -> langs={"en"} (no French prompt). CUDA-only: fast_streaming.py
    # hard-gates on torch.cuda.is_available(), so there is no cpu path to claim.
    ("breeze_tts2", "breeze_tts2", "runners/breeze_tts2_runner.py", {"en"},        ["cuda"],             None,   True),
    # MiraTTS (Yatharth Sharma, MIT): 0.5B LLM-TTS + FastBiCodec, 48kHz (FlashSR upsample),
    # ~6GB VRAM, zero-shot cloning from a reference wav. CUDA-only: the model hard-imports
    # lmdeploy and builds a TurboMind engine (no transformers fallback). lmdeploy's listed
    # GPU support stops at Ada (sm89) — Linux-3090 (Ampere) is the clean rig; Win-5090
    # (Blackwell sm120) is a stretch (prebuilt TurboMind wheel may lack sm120 kernels).
    ("miratts",     "miratts",    "runners/miratts_runner.py",    {"en"},        ["cuda"],               None,   True),
    # OuteTTS 1.0 (edwko/OuteAI, CC-BY-NC-SA-4.0 + Llama-3.2): ~1B Llama-3.2-1B LLM-TTS,
    # DAC codec. Does BOTH preset voices (default lens) and wav cloning (cloning lens).
    # HF/transformers backend (no llama.cpp compile); also has CPU/Metal backends, so
    # cross-rig incl. Mac. Multilingual (12 high-data langs incl. English).
    ("outetts",     "outetts",    "runners/outetts_runner.py",    {"en", "fr"},  ["cpu", "cuda", "mps"], None,   True),
    # Parler-TTS (parler-tts/*, Apache-2.0): description-controlled TTS — the voice is
    # set by a natural-language prompt (gender/pitch/pace/quality), NOT a wav, so it's a
    # DEFAULT-VOICE model (can_clone=False; default lens only). T5 text encoder + decoder
    # LM -> DAC 44.1 kHz. English mini-v1 (langs={"en"}). cpu/cuda (mps via DAC
    # untested). variant "large" = parler-tts-large-v1 (2.33B) — one-line add once the
    # mini's speed/disk cost is known.
    ("parler",      "parler",     "runners/parler_runner.py",     {"en"},        ["cpu", "cuda"],        None,   False),
    # MeloTTS (myshell-ai/MeloTTS, MIT): VITS multi-speaker predefined-voice TTS, EN-US
    # speaker, 44.1 kHz. The base speaker engine OpenVoice v2 wraps — here benched
    # standalone as a fast CPU baseline. No cloning. langs includes "fr": MeloTTS ships a
    # per-language checkpoint, so the runner loads the FR model (-> runs the FR prompt);
    # EN/ES/FR/ZH only — JP/KR need extra g2p deps (mecab/unidic, g2pkk) not installed.
    ("melotts",     "melotts",    "runners/melotts_runner.py",    {"en", "fr", "es"}, ["cpu", "cuda", "mps"], None,   False),
    # Higgs Audio v3 TTS (Boson AI, Research/Non-Commercial, ~4B) — SERVER-BACKED, Linux-only.
    # First server-backed model in the bench: v3 ships no modeling_*.py / auto_map and the
    # higgs_multimodal_qwen3 class isn't in stock transformers, so there's no single-process
    # Python path — the only supported inference is a Docker container running `sgl-omni
    # serve` (OpenAI-style HTTP /v1/audio/speech). higgs_v3_runner.py is a thin HTTP client
    # (no torch/model in its venv); stand the server up manually first (see install.sh
    # header + the runner docstring). 24 kHz, 100 langs, zero-shot in-context cloning.
    ("higgs_v3",    "higgs_v3",   "runners/higgs_v3_runner.py",   {"en", "fr"},  ["cuda"],  None,   True),
    # Higgs Audio v2 (Boson AI, Apache-2.0) — still NOT registered: the installable
    # boson_multimodal (latest main) ships only the v1 HiggsAudioModel architecture, but
    # the v2 checkpoint (bosonai/higgs-audio-v2-generation-3B-base) is a different, larger
    # arch (DualFFN). Loading v2 weights into v1 code fails at the embedding layer even
    # after patching the unregistered model_type. runners/higgs_runner.py is kept on disk
    # for when Boson ships the v2 model class to the package; v3 supersedes it via the
    # server path above. Re-add a v2 line here if/when that class lands.
    # DramaBox (Resemble AI, LTX-2 Community License/NC) — expressive dialogue TTS, an
    # IC-LoRA fine-tune of the LTX-2.3 3.3B audio-only DiT (flow-matching). Prompt-driven
    # voice + emotion/laughs/sighs (runner wraps plain prompts in a neutral speaker
    # description) AND optional 10s+ wav cloning -> can_clone=True, populates both lenses.
    # 48 kHz out. Source-clone install (venvs/dramabox/src) + a bnb-4bit Gemma-3-12B text
    # encoder; ~18 GB VRAM peak (audio-only mode frees LTX's video stack) -> fits 5090 +
    # 3090. English (langs={"en"} -> FR prompt skipped). CUDA-only.
    ("dramabox",    "dramabox",   "runners/dramabox_runner.py",   {"en"},        ["cuda"],  None,   True),
    # dots.tts (rednote-hilab, Apache-2.0, 2B) — fully-continuous AR TTS: semantic encoder
    # + LLM + flow-matching acoustic head over a 48 kHz AudioVAE (no codec tokens). Zero-shot
    # cloning from a reference wav (+ sibling .txt transcript for continuation cloning); pure
    # cloning model, so a no-reference run clones the bundled chris clip (bench default-voice
    # convention) -> can_clone=True populates both lenses.
    # Multilingual (24 langs incl. en/fr -> runs the FR prompt). pip package `dots_tts`,
    # source-clone editable install (venvs/dots_tts/src); weights snapshot-download from HF
    # on first run. CUDA-only here (bf16 backbone, ~2B; Ampere/3090 ok). Best on Seed-TTS-Eval.
    ("dots_tts",    "dots_tts",   "runners/dots_tts_runner.py",   {"en", "fr"},  ["cuda"],  None,   True),
    # Miso TTS 8B (Miso Labs, modified-MIT) — Sesame-CSM architecture scaled to 8B:
    # Llama-8B backbone + Llama-300M audio decoder over 32 Mimi codebooks, 24 kHz.
    # Same conversational cloning paradigm as sesame (reference text+audio as a
    # prior turn from speaker 0); default mode = speaker 0, no context. Source-clone
    # import (venvs/miso/src) — upstream pins torch==2.4.0 but runs on cu128 torch
    # 2.7.1 + torchtune 0.6.1; the runner stubs the silentcipher watermark and swaps
    # the gated llama tokenizer for the unsloth mirror (see runner docstring).
    # English. CUDA-only: 8B bf16 ~16 GB VRAM (fits 5090 + 3090).
    ("miso",        "miso",       "runners/miso_runner.py",       {"en"},        ["cuda"],  None,   True),
    # LongCat-AudioDiT (Meituan, MIT) — non-autoregressive diffusion TTS that generates
    # directly in a Wav-VAE waveform latent space (no mel, no codec tokens): Wav-VAE + DiT
    # backbone, ODE-sampled over NFE steps, adaptive projection guidance (APG). SOTA-ish
    # zero-shot cloning on Seed (3.5B: EN SIM 0.786 / ZH SIM 0.818). Does BOTH zero-shot
    # default voice (no prompt) and reference-wav cloning (reference text prepended, like
    # sesame/miso -> sibling .txt required) -> can_clone=True, both lenses. ZH + EN only
    # (langs={"en"} -> FR prompt skipped). Source-clone import (venvs/longcat/src;
    # `import audiodit` auto-registers the model with transformers>=5.3). Two sizes share
    # the venv+runner; --variant picks the HF checkpoint. CUDA-only (DiT + fp16 VAE), 24 kHz.
    ("longcat_1b",   "longcat",   "runners/longcat_runner.py",    {"en"},        ["cuda"],  "1b",   True),
    ("longcat_3p5b", "longcat",   "runners/longcat_runner.py",    {"en"},        ["cuda"],  "3.5b", True),
    # FireRedTTS3 documents 24 languages; its French is genuinely excellent:
    # the canonical FR prompt cloned from reference/juliette.wav scores WER 0.000.
    # CROSS-LINGUAL cloning measured WER 0.867 (French text, English house reference),
    # BUT that run used the truncated house transcript (fixed 2026-10-20), so the
    # figure is suspect until re-measured. The harness passes one --reference
    # to every prompt, so its only FR condition is cross-lingual. Thus langs={"en"}
    # is a harness-condition limit, NOT a model limit; do not "fix" it from the model
    # card (see docs/known-issues.md, issue #8).
    # The 0.96 s "female." prompt-1 collapse was the truncated house transcript, not
    # the model: with the full transcript prompt 1 is 1.92 s at WER 0.0. See
    # docs/known-issues.md (Cross-cutting, 2026-10-20).
    # CUDA-only: hard-coded flash-attn.
    ("firered3",    "firered3",   "runners/firered3_runner.py",   {"en"},        ["cuda"],  None,   True),
    # VoxMel (VoxDance-Lab): tokenizer-free AR mel TTS (Qwen2.5 + flow head + Haar residual
    # tiers + Vocos). Reference-only: the no-reference run clones house Chris.
    ("voxmel_06b",  "voxmel",     "runners/voxmel_runner.py",     {"en"},        ["cpu", "cuda"], "06b", True),
    ("voxmel_03b",  "voxmel",     "runners/voxmel_runner.py",     {"en"},        ["cpu", "cuda"], "03b", True),
    # AuK: pure cloners, one venv + runner; --variant picks Base or Flash.
    # Cross-lingual FR from the English reference measured WER 0.267 (first 11/15
    # words verbatim). CUDA-only, torch attention (no flash-attn needed). Duration
    # is caller-supplied; see the runner's RTFx comparability caveat.
    ("auk_base",    "auk",        "runners/auk_runner.py",        {"en", "fr"},  ["cuda"],  "base", True),
    ("auk_flash",   "auk",        "runners/auk_runner.py",        {"en", "fr"},  ["cuda"],  "flash", True),
    # Orpheus-TTS (Canopy Labs, Apache-2.0): 3B Llama speech-LM -> SNAC codec, 24 kHz,
    # streaming (~200 ms TTFA). Served via vLLM (orpheus-speech pkg, AsyncLLMEngine) ->
    # CUDA-only. PRESET-VOICE only (named voices, no wav cloning) -> can_clone=False,
    # default lens only. English -> langs={"en"}, FR prompt skipped. Gated HF
    # repo (accept the license once). Re-queued from the Windows-blocked list: the only
    # blocker was vLLM's no-Blackwell-wheel wall, native on the Ampere 3090.
    ("orpheus",     "orpheus",    "runners/orpheus_runner.py",    {"en"},        ["cuda"],  None,   False),
    # CosyVoice 3 (FunAudioLLM, Apache-2.0): 0.5B Qwen LLM-TTS + flow-matching, 24 kHz,
    # zero-shot multilingual cloning. Source-clone import (venvs/cosyvoice/src + its
    # third_party/Matcha-TTS). PURE CLONING (no preset voice -> NO_PRESET_VOICE in
    # publish.py/vote.py): default lens uses the house ref (chris_hemsworth_15s), cloning
    # lens uses the supplied wav; both need the reference's literal transcript (sibling
    # .txt). langs includes "fr" (ZH/EN/JA/KO/yue+) -> FR prompt runs. CUDA-only (fp16).
    ("cosyvoice",   "cosyvoice",  "runners/cosyvoice_runner.py",  {"en", "fr"},  ["cuda"],  None,   True),
    # LFM2.5-Audio-1.5B (Liquid AI, LFM Open License v1.0) — end-to-end omni speech<->text
    # model; we bench its TTS mode (sequential generation) only. PREDEFINED-VOICE (4 voices
    # via system prompt, no wav cloning -> can_clone=False, default lens). Single-process
    # `pip install liquid-audio` (py>=3.12), in-process torch model, 24 kHz, English-only.
    # cpu+cuda (cross-rig). NOT in NO_PRESET_VOICE.
    ("lfm2_audio",  "lfm2_audio", "runners/lfm2_audio_runner.py", {"en"},        ["cpu", "cuda"], None,  False),
    # LFM3-Audio-2B (Liquid AI, LFM Open License v1.0) — successor omni audio model, own
    # row (new backbone + LiquidCodec + parallel audio-token decoding). TTS mode via stock
    # transformers ==5.20.2 + trust_remote_code (revision pinned in the runner), 24 kHz.
    # PREDEFINED-VOICE (female/male via system prompt, no cloning -> default lens).
    # fr/es measured WER 0.0 on bench prompts 5/6 -> langs en/fr/es. cpu+cuda.
    ("lfm3_audio",  "lfm3_audio", "runners/lfm3_audio_runner.py", {"en", "fr", "es"}, ["cpu", "cuda"], None,  False),
    # MioTTS (Aratako) — LLM-codec TTS, SERVER-BACKED, runs on Linux-3090 (reuses its
    # llama.cpp). A llama.cpp/Ollama OpenAI server (emits MioCodec tokens) + the
    # MioTTS-Inference run_server.py REST orchestrator (decodes via MioCodec torch -> 44.1 kHz
    # wav); miotts_runner.py is a thin HTTP client (no torch in its venv -> SERVER_BACKED).
    # Pure zero-shot cloner, base64 reference in-band (no bind-mount, no transcript) ->
    # NO_PRESET_VOICE (cloning board only, like cosyvoice). The two sizes share runner+venv+
    # servers; --variant is labeling only (the LLM server hosts one GGUF at a time, so each
    # size benches in its own server session). 0.6B = Apache-2.0, 0.1B = Falcon-LLM. EN/JA.
    ("miotts_01b",  "miotts",     "runners/miotts_runner.py",     {"en"},        ["cuda"],  "0.1b", True),
    ("miotts_06b",  "miotts",     "runners/miotts_runner.py",     {"en"},        ["cuda"],  "0.6b", True),
    # WavTTS (cwx-worst-one / worstchan, MIT code / CC-BY-NC-4.0 weights) — zero-shot TTS
    # that generates DIRECTLY in the raw waveform space (no mel, no VAE latent, no codec
    # tokens): a flow-matching DiT (WavTTS_Large, 1152x28, ~673M) built on the F5-TTS
    # codebase, 16 kHz. PURE CLONING (reference wav + sibling .txt transcript, like
    # cosyvoice/longcat) -> NO_PRESET_VOICE in publish.py / arena/build_manifest.py
    # (cloning board only; default lens clones the house chris_hemsworth ref). ZH/EN only
    # (Emilia ZH_EN, pinyin tokenizer) -> langs={"en"}, FR prompt skipped. The
    # `wavtts` package is an editable clone in venvs/wavtts/src; the checkpoint
    # cached_path-downloads from HF on first run. CUDA-only (NFE-50 DiT diffusion);
    # torchaudio.load is monkey-patched to soundfile so torchcodec stays dormant (f5tts trick).
    ("wavtts",      "wavtts",     "runners/wavtts_runner.py",     {"en"},        ["cuda"],  None,   True),
    # VoXtream3 (herimor/voxtream3, MIT + Apache-2.0 code / CC-BY-NC-4.0 weights) — full-stream
    # zero-shot multilingual cloner over 24 kHz Kyutai Mimi (32 codebooks) with decomposed IPA
    # phonemes, hybrid AR+MoG head, and ReDimNet2-B3 speaker encoder (~573M full stack). PURE
    # CLONING (wav-only, no transcript, no preset voice -> NO_PRESET_VOICE; default lens clones
    # house chris_hemsworth_15s.wav). 80 languages; en->fr and en->es both measured 0.000 WER in
    # Windows smoke -> langs={"en", "fr", "es"}. CUDA + CPU GGUF q8_0 (>1.5x RTFx on CPU -> not
    # in GPU_CLASS).
    ("voxtream3",   "voxtream",   "runners/voxtream3_runner.py", {"en", "fr", "es"}, ["cpu", "cuda"], None, True),
]


# Every language the bench has a canonical prompt in (bench.PROMPTS /
# scoring.prompts.PROMPTS). A model's `langs` must be a subset: declaring a
# language with no prompt is dead weight, and a typo ("sp", or the bare string
# "en" instead of {"en"}) would otherwise fail silently — `"fr" in "en"` is
# False, so a stringly-typed entry just quietly skips every non-English prompt.
BENCH_LANGS = frozenset({"en", "fr", "es"})

_BAD_LANGS = {
    _e[0]: _e[3] for _e in MODELS
    if not isinstance(_e[3], (set, frozenset))
    or "en" not in _e[3]
    or not set(_e[3]) <= BENCH_LANGS
}
if _BAD_LANGS:
    raise AssertionError(
        "harness.MODELS `langs` must be a set containing 'en' and drawn from "
        f"BENCH_LANGS {sorted(BENCH_LANGS)} — offending entries: {_BAD_LANGS}")


# GPU-class models: measured sub-realtime (<0.5x RTF) on the best available
# CPU/MPS device, or they OOM / time out there. They only make sense on a CUDA
# rig. On a machine where CUDA isn't available, build_cells skips them by
# default (pass include_gpu_class=True / `bench.py --all` to force them in) so a
# non-CUDA pass doesn't burn time on models that can't be deploy candidates
# there. Tagged from the May 2026 Apple-M4 pass; they still run on Windows/Linux
# CUDA rigs unchanged. See docs/known-issues.md.
GPU_CLASS = {
    "f5tts", "indextts", "indextts25", "voxcpm", "qwentts", "sesame", "mars5",
    "chatterbox", "magpie",
    "fish_s2", "metavoice", "step_editx",
    # drama3: 38.6 GB FP8 MoE, experts offloaded to RAM -- CUDA-only port, no CPU path.
    "drama3",
    # zonos3_small: 61B MoE, NVFP4 experts offloaded to RAM -- CUDA-only, no CPU path.
    "zonos3_small",
    # higgs_v3: server-backed CUDA model (the sgl-omni container runs on the GPU); the
    # thin HTTP-client venv would report cuda unavailable, so tag it gpu-class so non-CUDA
    # rigs skip it by default rather than trying to reach a server that isn't there.
    "higgs_v3",
    # dramabox: ~18 GB VRAM, 3.3B DiT + 12B 4-bit text encoder — CUDA-only (no CPU/MPS path).
    "dramabox",
    # dots_tts: 2B bf16 AR + flow-matching head — CUDA-only here (no CPU/MPS path benched).
    "dots_tts",
    # miso: 8B bf16 CSM — CUDA-only (fp32 CPU would need ~33 GB RAM, far sub-realtime).
    "miso",
    # longcat: DiT + fp16 Wav-VAE diffusion — CUDA-only (no CPU/MPS path benched).
    "longcat_1b", "longcat_3p5b",
    # orpheus: 3B Llama + vLLM — CUDA-only (vLLM has no CPU path here).
    "orpheus",
    # cosyvoice: 0.5B LLM + fp16 flow-matching — CUDA-only (no CPU/MPS path benched).
    "cosyvoice",
    # wavtts: NFE-50 raw-waveform DiT diffusion (~673M) — CUDA-only (no CPU/MPS path benched).
    "wavtts",
    # miotts: server-backed (the llama.cpp LLM + MioCodec servers run on the GPU); the
    # thin HTTP-client venv has no torch, so tag gpu-class to skip non-CUDA rigs by default.
    "miotts_01b", "miotts_06b",
}


# Server-backed models: inference happens in an external HTTP server (Docker), not in the
# runner process. Their client venv has NO torch, so detect_cuda() (which imports torch in
# the venv) can't see the GPU — build_cells uses detect_cuda_smi() for these instead so the
# cuda cell still builds on a CUDA rig. See harness comment on the MODELS entry + install.sh.
SERVER_BACKED = {
    "higgs_v3",
    # vibevoice_15b: ~0.03-0.07x RTF on M4 CPU (long-form times out at 600s) and
    # OOMs at load on mps (10.94 GiB > 16 GB). Runs on CUDA rigs; skip on non-CUDA.
    "vibevoice_15b",
    # miotts: inference is in the llama.cpp LLM server + MioTTS REST orchestrator; the
    # client venv has no torch, so build_cells uses detect_cuda_smi() for these.
    "miotts_01b", "miotts_06b",
}

# Phonon runs on the torch-free `ptts` runtime, so detect_cuda() can't see the GPU either.
# Its cuda cell needs a GPU (nvidia-smi) AND a ptts build that lists "cuda": the PyPI wheel
# lists only "cpu", so rigs on the wheel keep the cpu cell alone.
PTTS_CUDA = {"phonon_31m", "phonon_40m"}

# Hojo-TTS-Light runs on ONNX Runtime with no torch in the venv, so detect_cuda() can't
# see the GPU. Its cuda cell needs a GPU (nvidia-smi) AND an onnxruntime build that
# exposes the CUDA execution provider (onnxruntime-gpu, not the CPU wheel).
ORT_CUDA = {"hojo_40m", "hojo_80m"}

# ribt is a cargo-built CLI with no Python ML stack in its venv. Its cuda cell needs a GPU
# (nvidia-smi) AND the cuda-feature binary that install builds (venvs/ribt/target-cuda).
BIN_CUDA = {"ribt": "venvs/ribt/target-cuda/release/ribt-tts",
            "zonos3_mini": "venvs/zonos3/bin-cuda/zonos3-server"}


def venv_python(venv_dir: str) -> Path:
    """Resolve the python.exe / bin/python path for a venv on this OS."""
    root = REPO / "venvs" / venv_dir
    if sys.platform.startswith("win"):
        return root / "Scripts" / "python.exe"
    return root / "bin" / "python"


def _probe(py: Path, code: str) -> bool:
    try:
        out = subprocess.run(
            [str(py), "-c", code],
            capture_output=True, text=True, timeout=30,
        )
        return "True" in out.stdout
    except (subprocess.TimeoutExpired, OSError):
        return False


def detect_cuda(py: Path) -> bool:
    return _probe(py, "import torch; print(torch.cuda.is_available())")


def detect_cuda_smi() -> bool:
    """Torch-free CUDA probe via `nvidia-smi -L`. Used for SERVER_BACKED models whose thin
    client venv has no torch — detect_cuda would always report False there, so the cuda
    cell would never build even on a CUDA rig. nvidia-smi listing a GPU is enough signal
    that the sgl-omni server can run on this machine."""
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=10)
        return out.returncode == 0 and "GPU 0" in out.stdout
    except (subprocess.SubprocessError, OSError):
        return False


def detect_mps(py: Path) -> bool:
    # Apple-Silicon GPU availability. Most venvs report it via torch's MPS
    # backend; MLX-only venvs (e.g. voxtral, maya1's Mac path) have no torch, so
    # fall back to MLX's own Metal probe. Either signal means the "mps" cell is
    # runnable on this rig.
    return _probe(
        py,
        "ok = False\n"
        "try:\n"
        "    import torch; b = getattr(torch.backends, 'mps', None); ok = bool(b and b.is_available())\n"
        "except Exception: pass\n"
        "if not ok:\n"
        "    try:\n"
        "        import mlx.core as mx; ok = mx.metal.is_available()\n"
        "    except Exception: pass\n"
        "print(ok)",
    )


def build_cells(reference=None, requested_models=None, requested_devices=None,
                verbose=True, include_gpu_class=False, skipped_out=None):
    """Return the list of runnable (model, device) cells on this machine.

    `requested_models` / `requested_devices`: optional sets to filter. If
    `reference` is truthy, predefined-voice-only models (can_clone=False) are
    skipped, matching bench.py's behavior. Cells with missing venvs or
    unavailable devices are silently dropped (with a printed note if verbose).

    GPU-class models (see GPU_CLASS) are skipped on a rig where CUDA isn't
    available unless `include_gpu_class` is True. When `skipped_out` is a list,
    one dict per skipped (model, device) is appended so callers can mark them in
    their output instead of dropping them silently.
    """
    cells = []
    for (model_name, venv_dir, runner_rel, langs,
         model_devices, variant, can_clone) in MODELS:
        if requested_models and model_name not in requested_models:
            continue
        if reference and can_clone is False:
            continue
        py = venv_python(venv_dir)
        if not py.exists():
            if verbose:
                print(f"skip {model_name}: venv not installed ({py})")
            continue
        if model_name in SERVER_BACKED:
            # Torch-free venv: probe the GPU via nvidia-smi, not torch in the venv.
            cuda_ok = ("cuda" in model_devices) and detect_cuda_smi()
        elif model_name in PTTS_CUDA:
            cuda_ok = ("cuda" in model_devices) and detect_cuda_smi() and _probe(
                py, "import ptts; print('cuda' in ptts.available_devices())")
        elif model_name in ORT_CUDA:
            cuda_ok = ("cuda" in model_devices) and detect_cuda_smi() and _probe(
                py, "import onnxruntime as o; print('CUDAExecutionProvider' in o.get_available_providers())")
        elif model_name in BIN_CUDA:
            exe = REPO / (BIN_CUDA[model_name] + (".exe" if sys.platform.startswith("win") else ""))
            cuda_ok = ("cuda" in model_devices) and exe.is_file() and detect_cuda_smi()
        else:
            cuda_ok = ("cuda" in model_devices) and detect_cuda(py)
        mps_ok = ("mps" in model_devices) and detect_mps(py)
        if model_name in GPU_CLASS and not cuda_ok and not include_gpu_class:
            if verbose:
                print(f"skip {model_name}: gpu-class — sub-realtime without CUDA "
                      f"on this rig (pass --all to include)")
            if skipped_out is not None:
                for device in model_devices:
                    if device == "cuda":
                        continue
                    if requested_devices and device not in requested_devices:
                        continue
                    skipped_out.append({
                        "model": model_name, "device": device,
                        "variant": variant, "can_clone": can_clone,
                        "langs": frozenset(langs),
                        "reason": "gpu-class: sub-realtime without CUDA (--all to include)",
                    })
            continue
        for device in model_devices:
            if device == "cuda" and not cuda_ok:
                continue
            if device == "mps" and not mps_ok:
                continue
            if requested_devices and device not in requested_devices:
                continue
            cells.append({
                "model": model_name, "device": device, "variant": variant,
                "langs": frozenset(langs), "can_clone": can_clone,
                "venv_python": py, "runner": REPO / runner_rel,
            })
    return cells


def run_cell(cell, text, out_wav, language="en", runs=1, reference=None,
             timeout=600) -> list[dict]:
    """Run one (model, device) cell with N back-to-back generations.

    Returns one dict per run from the runner's JSON-line stdout. On failure
    returns a single dict with ok=False. The first row gets a wall_s key
    measuring total subprocess wall time (load + all runs).
    """
    cmd = [
        str(cell["venv_python"]), str(cell["runner"]),
        "--text", text, "--out", str(out_wav),
        "--device", cell["device"], "--runs", str(runs),
        "--language", language,
    ]
    if cell.get("variant"):
        cmd += ["--variant", cell["variant"]]
    if reference:
        cmd += ["--reference", str(reference)]

    # Hide the GPU from cpu cells. Several libraries ignore a requested device
    # and autodetect CUDA (IndexTTS2 with device=None, StyleTTS2 hard-codes it),
    # which silently published GPU timings as CPU rows.
    env = None
    if cell["device"] == "cpu":
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1"}

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return [{"ok": False, "error": f"timeout {timeout}s", "run_index": 0,
                 "wall_s": time.perf_counter() - t0}]
    wall = time.perf_counter() - t0

    parsed = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            parsed.append(json.loads(line))
        except json.JSONDecodeError as e:
            parsed.append({"ok": False, "error": f"json parse failed: {e}", "run_index": -1})

    if not parsed:
        tail = " ".join(proc.stderr.strip().splitlines()[-3:])[:300] if proc.stderr else ""
        return [{"ok": False, "error": f"no json in stdout. stderr: {tail}",
                 "run_index": 0, "wall_s": wall}]

    parsed[0]["wall_s"] = wall
    return parsed


def play_wav(wav_path) -> None:
    """Play a wav file synchronously through the OS default player. Best-effort."""
    wav_path = str(wav_path)
    if sys.platform == "win32":
        try:
            import winsound
            winsound.PlaySound(wav_path, winsound.SND_FILENAME)
            return
        except Exception as e:
            print(f"  (playback failed: {e})")
            return
    if sys.platform == "darwin":
        subprocess.run(["afplay", wav_path], check=False)
        return
    for tool in ("aplay", "paplay"):
        try:
            subprocess.run([tool, wav_path], check=False)
            return
        except FileNotFoundError:
            continue
