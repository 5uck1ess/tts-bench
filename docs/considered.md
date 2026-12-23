# Considered but skipped or deferred

Models that were evaluated for inclusion and intentionally left out (or deferred to a later rig pass), with the reason. The bar lives in `harness.py`'s scope: must install cleanly cross-platform in a self-contained venv, fit the runner protocol (text in → wav out, single process), and have a license that permits redistribution of benchmark results. CPU support is preferred but no longer required as of 2026-05-24 — CUDA-only models can be added if they fail gracefully on non-CUDA rigs. On Linux, a model whose only supported path is a Docker/HTTP server may be added as a server-backed row (the runner is a thin client; `higgs_v3` was the first). When two candidates are otherwise comparable, prefer the one with 48 kHz output, and state the native sample rate when proposing a model.

A 2026-05-24 update added a Linux-3090 rig to the bench. Several entries below were originally skipped because of Windows-only blockers (vLLM Blackwell wheels, Linux-only compiled extensions, etc.); those become re-evaluable on the Linux rig and are flagged below where applicable.

## Future enhancement (queued, not yet implemented)

- **[VibeVoice-Large 9B](https://huggingface.co/aoi-ot/VibeVoice-Large)** (Microsoft's 9B variant, redistributed under MIT via `aoi-ot/VibeVoice-Large` and `vibevoice/VibeVoice-7B` — same weights, two naming conventions: "7B" labels by Qwen2.5-7B LLM backbone count, "9B" by total params including audio components). ~20-24 GB VRAM at fp16. Fits Win-5090 (32 GB) comfortably, **borderline on Linux-3090 (24 GB)** — KV cache for our 100+ token prompts may push it over. Fails Mac M4 (16 GB). For now we ship VibeVoice-1.5B (3B total, ~7 GB VRAM) as the cross-rig mid-tier addition; Large 9B is the quality-ceiling future enhancement, gated on either (a) confirming the 3090 fits the model with our prompts or (b) shipping a 4-bit quantized GGUF variant (community has `FluffyBunnies/vibevoice-onnx-int4` and `callgg/vibevoice-bf16` as candidates).

- **[Fish Audio S2 / S2-Pro](https://github.com/fishaudio/fish-speech)** (current `main` branch, 4B params). **Reclassified 2026-05-24 from skipped to queued for the Linux-3090 pass.** Prior block was "Linux/WSL only per official docs; Windows native unsupported" — that's resolved on a native Linux rig. 24 GB VRAM floor barely fits the 3090. Still needs a Python wrapper to orchestrate the 3-stage CLI pipeline (DAC encode → text2semantic → DAC decode) so the runner sees `text in → wav out`. Wrapper is ~1-2 days of work. Will run on Linux-3090 only; Win + Mac rows show fail (documented). Research-license non-commercial (benchmark redistribution OK).

- **[MOSS-TTS-Realtime](https://github.com/OpenMOSS/MOSS-TTS)** (OpenMOSS, 1.7B, `MossTTSRealtime` architecture, Apache 2.0). Streaming/real-time TTS for low-latency voice agents — upstream advertises a TTFB of 180 ms via incremental synthesis with multi-turn context. Needs a streaming-bench lens (sub-sentence latency, time-to-first-chunk, mean inter-chunk gap) which our current harness doesn't measure. A non-streaming wrapper would understate the model's design point — the 180 ms claim only shows up when the harness watches the first audio frame rather than the full tensor. Queued behind the "streaming bench lens" future enhancement (see [tasks.md](tasks.md)). The non-realtime siblings MOSS-TTS-Nano (100M) + MOSS-TTS flagship (8B) are in the harness as of 2026-05-25.

- **[MOSS-TTSD / MOSS-VoiceGenerator / MOSS-SoundEffect](https://github.com/OpenMOSS/MOSS-TTS)** (OpenMOSS, 1.7B-8B, Apache 2.0). Three sibling models in the MOSS-TTS family with different task shapes:
  - **MOSS-TTSD** is a *dialogue* model (multi-speaker, ultra-long dialogues). The harness's `(text in → wav out)` contract assumes single-speaker monologue prompts; benching TTSD against single-speaker models would compare apples to oranges. Closer fit: a Dia-style "dialogue bench" track once one exists.
  - **MOSS-VoiceGenerator** is a *voice design* model — generates voices from text prompts without any reference speech. Task shape is "describe a voice → produce a speaker embedding/wav", orthogonal to either predefined or cloning TTS.
  - **MOSS-SoundEffect** generates sound effects, not speech. Out of scope for a TTS bench.
  All three deferred until a separate task-shape track exists for each.

_Implemented & live (no longer queued):_ **[Zonos2](https://github.com/Zyphra/ZONOS2)** (Zyphra, Apache-2.0, `Zyphra/ZONOS2`, 44.1 kHz) — added as `zonos2` and **benched + scored + published from the Linux-3090 on 2026-07-21** (cloning board / `kind=cloning`; pure zero-shot cloner, in `NO_PRESET_VOICE`; en/de/zh, `multilingual=False`). Sparse MoE ~900M active / 8B total; successor to `zonos` (v0.1), which it supersedes. **Linux-only, Windows-incapable** — `uv sync` builds a compiled sgl-kernel/flashinfer stack and `TTSLLM` spins up an internal sglang-style engine (paged KV cache sized to fill VRAM → grabs ~21 GB, reports whole-GPU `peak_vram_mb` like vLLM/Orpheus), so Linux owns the whole pipeline (Win/Mac show fail rows). **Speed:** warm RTFx ~2.0–2.1× (rises with clip length), cold TTFA 2.5–8.3 s. **Scores:** UTMOS 4.282 / WER 0.082 / **SIM 0.355 — quality (UTMOS) is strong but speaker-similarity to the house ref is low, well below the top cloners (echo 0.86 / indextts 0.82)**. Three runner gotchas caught on first execution (all fixed, see `runners/zonos2_runner.py` VERIFIED header): (1) `generate_one()` returns audio as raw PCM float32 **bytes**, not a tensor — the draft length calc undercounted `audio_s` to ~1 sample (RTFx ~0); (2) default `max_tokens=1024` truncated the long paragraph at ~11.9 s mid-sentence (in-process path doesn't auto-raise to the model limit like the server) — pass `resolve_max_tokens()`; (3) with that lifted the default `memory_ratio=0.9` left only ~2.1 GB free → DAC vocoder OOM on the full clip — `memory_ratio=0.8`.

_Implemented & live (no longer queued):_ **LFM2.5-Audio-1.5B** — added to the harness as `lfm2_audio` and **published to the default board 2026-06-22** (predefined-voice / `kind=predefined`; its TTS mode offers 4 preset voices, verified no cloning; 24 kHz; English-only; single-process `pip install liquid-audio`, cross-rig cpu+cuda). See `runners/lfm2_audio_runner.py` + `docs/known-issues.md`.

_Implemented & live (no longer queued):_ **MioTTS 0.1B + 0.6B** — added to the harness as `miotts_01b` / `miotts_06b` (server-backed: a llama.cpp/Ollama LLM emits MioCodec tokens → the MioTTS REST server decodes to 44.1 kHz wav; thin HTTP-client runner `runners/miotts_runner.py` à la `higgs_v3`). **Benched + full-published + scored from the Linux-3090 on 2026-06-23** (cloning board / `kind=cloning` — pure zero-shot cloner, in `NO_PRESET_VOICE`; EN/JA, English first-class). Scores: **0.1B** clean (UTMOS 3.6–4.4, WER ≤0.18, SIM ~0.36–0.38); **0.6B** mostly good but **p1 cold over-generated to ~17 s on the short prompt → UTMOS 1.34 / WER 0.43 / SIM 0.26** — LLM-codec length instability, model-inherent (cf. cosyvoice p1), kept visible on purpose so the board reflects its real, sometimes-bad quality. Licenses: inference code MIT; 0.1B Falcon-LLM, 0.6B Apache-2.0. See `runners/miotts_runner.py` + `docs/known-issues.md`.

_Implemented & live (no longer queued):_ **sanoTTS (Ampixa)** — surfaced 2026-09-05 from the r/LocalLLaMA release thread ([post](https://www.reddit.com/r/LocalLLaMA/comments/1w6lmmg/)). Added to the harness as **`sanotts_amy`** (1.46M, 22.05 kHz) and **`sanotts_heart_nano`** (294,279 params, 24 kHz) — a family of numpy-only distilled voices (Piper/Kokoro teachers) that run on a $3 ESP32-S3. Clears all four bars easily: `pip install "sanotts[espeak]"` with **no torch and no onnxruntime** (the cheapest install on the board), a clean `Synthesizer(voice=...).synthesize(text) → .audio/.sample_rate` API, GPL-3.0 weights + MIT runtime (ungated; `GPL-3.0` already exists in `MODEL_LICENSE`), and it lands in a **size tier the board had nothing in** — an order of magnitude below `kittentts` (15M) and `inflect_nano`. The value case is sharper than "another small model": its README benchmarks itself *against two of our own rows*, claiming SCOREQ 4.13 / UTMOS 4.10 for amy vs Inflect Nano 3.65 and KittenTTS 3.58, so our Linux scoring pass is an independent check on a claim that went viral. Preset-only, no cloning → Default lens only (in neither `NO_PRESET_VOICE` nor `_PRESET_AND_CLONE`). CPU-only, English-only for the two benched voices.

_Implemented & live (no longer queued):_ **KittenTTS 2 + KittenTTS Nano 0.8 (KittenML)** — surfaced 2026-10-22 from the r/LocalLLaMA release thread ([post](https://www.reddit.com/r/LocalLLaMA/comments/1xc48or/)). **Three new rows, published on Windows 2026-10-22:** `kittentts2` (1.7B ternary speech LM through the `kittenml` torch engine, cpu+cuda, 115 preset voices + cloning → `_PRESET_AND_CLONE`, en/fr/es via its own French/Spanish voices), `kittentts2_cpp` (same model through KittenML's llama.cpp fork `kitten_tts_cpp`, CPU-only, presets only — raw-audio cloning needs an offline prep step → default lens only), and `kittentts08` (Nano 0.8, 15M ONNX, the successor to `kittentts` = Nano 0.1). **Nano 0.8 is its own row, not a re-bench of `kittentts`**, so 0.1 keeps its arena votes (Tym, 2026-10-22). License bar: weights are the Stellon Labs Community License, which allows "evaluation and testing" as non-commercial use — publishing bench outputs is in scope. Engine pair benched on purpose: KittenML's "runs real time on a CPU" claim points at the C++ engine, so the two rows make the engine speed delta visible (it turned out to be none — see known-issues). By ear (Tym): KittenTTS 2 is far better than Kitten 1, Nano 0.8 beats 0.1, torch and C++ sound the same.

  **Only 2 of 11 voices are benched, deliberately.** The two carry the two headline claims and use different recipes (piperlite time-domain decoder vs the nano mel + ConvNeXt/iSTFT stack), so the pair makes the size-quality tradeoff attributable in a way one row cannot:
  - **`heart` (2.27M)** — *skipped*. The author calls it the best-sounding voice, but their own published SCOREQ ranks it **3.48, below amy's 4.13** at 1.6x the size, and it duplicates heart-nano's recipe without carrying a distinct claim. **Revisit if** a future release inverts that ordering, or if by-ear QA disagrees with the published SCOREQ.
  - **`hfc` / `kristin` / `amy-small` / `amy-1p8m` / `robot`** — *skipped* as same-recipe English siblings that would add rows without adding information.
  - **The five non-English voices** (Nepali, Hindi, Vietnamese, Indonesian, Chinese) — *skipped*: the bench's only non-English canonical prompt is **French**, which sanoTTS does not support, so there is no prompt to measure them with. **Revisit if** a French voice ships or the bench grows a per-language prompt set.

  **Known limit, benched honestly rather than worked around:** `heart-nano` has a hard **207 phoneme-token cap** and therefore *fails canonical prompt 3* (285 tokens; measured ceiling ~184 of its 253 chars). Upstream ships no long-form/chunking path, and the cap is not a free knob — it conditions the trained duration model via `length_hint = log1p(n)/log1p(max_tokens)`, so raising it would silently corrupt timing for every input. The cell is left to fail (precedent: `kokoro_mlx`'s prompt-2 crash), which is the honest reading of a real ceiling. See [known-issues.md](known-issues.md).

_Implemented & live (no longer queued):_ **Kokoro-Turbo** (`kokoro_turbo`, [`kirillvh/Kokoro-Turbo`](https://huggingface.co/kirillvh/Kokoro-Turbo), 79.8M params = 62.1M Kokoro + 17.7M complex ComVo vocoder / 32.1M real floats, 24 kHz, Apache 2.0) — contributor PR #80 by `kirillvh`. Clears all four bars: shares `venvs/kokoro` (zero new install dependencies), single-process runner (`runners/kokoro_turbo_runner.py`, pinned `revision=` + bounded-read SHA-256 verification of `kokoro_comvo.py`), Apache-2.0 redistribution, and replaces only `decoder.generator` while keeping Kokoro's text/duration/pitch frontend and `af_heart` voice pack — making the speed and quality delta directly attributable against `kokoro`. Preset-only across Kokoro's 28 English voices (`langs={"en"}`, `cpu` + `cuda`) → Default lens only, and **kept out of `SPEED_ONLY`** because its audio differs from stock Kokoro. Benched, published (`linux-default`), and scored (UTMOS/WER/health) on Linux-3090; Windows-5090 bench, by-ear A/B listen, Arena manifest redeploy, and NAQ pass remain pending.

_Implemented & live (no longer queued):_ **VelvetVoice Small + Pocket-TTS 18M** (`velvet_small` + `pocket_18m`, added 2026-12-07). [`YatharthS/VelvetVoice`](https://huggingface.co/YatharthS/VelvetVoice) (`ysharma3501/VelvetVoice`, Apache-2.0 code / CC-BY-4.0 weights) is not a newly trained TTS checkpoint: byte-for-byte tensor comparisons against `kyutai/pocket-tts-without-voice-cloning` confirm `velvet_small.pt` bundles unmodified Kyutai `english_18m_2026-10` (27.9M full stack = 15.56M LM + 2.62M Mimi dec + 9.75M Mimi enc — base non-`_refl`, clearing the reward-tuned skip rule above) + LavaSR v2 (`enhancer_v2`, 14.07M Vocos BWE, 48 kHz merge >12 kHz) + 27 precomputed Kyutai voice states, driven by an optimized CPU (`torch.jit.trace`/SDPA) and CUDA (4-step unrolled CUDA graphs, packed adaLN, one-pass local-attention Mimi decode) runtime. Paired deliberately with `pocket_18m` (stock `pocket-tts` v4.0.1 `english_18m_2026-10 @db04f0e6` in existing `venvs/pocket`, CPU-only 24 kHz) so the runtime speedup and LavaSR quality delta are directly attributable (the `audio8`/`audio8_fast` and `kokoro`/`kokoro_turbo` pattern). Both sit in `_PRESET_AND_CLONE` (default `"anna"` + zero-shot cloning, `langs={"en"}`, `flow_gain=1.0`). Two pieces in the repo are intentionally left out: (1) `velvet_mini.pt` (Kyutai `english_7m_2026-10`, 16.6M + 14.1M LavaSR = 30.7M) is plumbed in `runners/velvet_runner.py` (`--variant mini`) but not registered in this pass (revisit if the 7M tier is wanted alongside `pocket_18m`/`velvet_small`); (2) the optional 0.3B GGUF LLM text normalizer (`text_normalizer.gguf`, fine-tuned `MNN-Pocket-0.3B` — the source of HF's "0.3B params" tag) and Granite/MioCodec retrieval `VoiceLibrary` are not loaded (`auto_normalize=False` is upstream's default, the normalizer is model-agnostic `str -> str`, and our canonical prompts are already pre-normalized).

_Implemented & live (no longer queued):_ **VoXtream3** (`voxtream3`, [`herimor/voxtream3`](https://huggingface.co/herimor/voxtream3), [`herimor/voxtream`](https://github.com/herimor/voxtream) `voxtream==0.3.0`, added 2026-12-08). First representative of the VoXtream full-stream family on the board: 80 languages, decomposed IPA phonemes + language embedding, hybrid 3-AR + 1-MoG head over 24 kHz Kyutai Mimi (32 codebooks), and ReDimNet2-B3 speaker encoder. Full-stack tensor count: **573.4M** (`472.70M` generator `model.safetensors` incl. `16.25M` `mog_codebooks` + `96.15M` Mimi `kyutai/moshiko-pytorch-bf16` + `4.51M` ReDimNet2-B3; `540.3M` `nn.Parameters`). Pure zero-shot transcript-free cloner (`NO_PRESET_VOICE`, default lens clones `chris_hemsworth_15s.wav`); cross-lingual `en→fr` and `en→es` both scored 0.000 WER in Windows smoke (`langs={"en", "fr", "es"}`, `MODEL_CROSSLINGUAL`). Runs CUDA + CPU GGUF `q8_0` (`llama-cpp-python==0.3.38`, >1.5× RTFx on CPU). Code is MIT + Apache-2.0 (`NOTICE` credits SesameAI Depth Transformer); weights are **CC-BY-NC-4.0**. Note: the HF card includes an advisory *Out-of-Scope Use* line against non-consensual voice cloning ("including ... celebrities") rather than a binding Breeze-style §5(c) license clause; Tym approved adding and running it against the house ref on 2026-12-08.

_Implemented & live (no longer queued):_ **Chotu-TTS v0.3** (`chotu`, [`KingNish/Chotu-TTS-v0.3`](https://huggingface.co/KingNish/Chotu-TTS-v0.3), added 2026-12-16). Kokoro-82M distillation (v0.1 credited `Paradee-8M-v1.0` + `Kokoro-82M`; v0.3 ships 8 Kokoro English voices at `896 B` / `224 x float32` each, Kokoro's 178-symbol IPA `vocab.json`, `misaki` G2P, and teacher-fidelity evals). Pinned to revision `1af3810a` (`v0.3.4-s15`), flagship `chotu_tts_v0_3_int8_all.onnx` (`991,390 B`, `806,015` total params per `config.json` vs `792,489` cited in the README, including built-in 4-block ConvNeXt + 512-FFT COLA vocoder at 24 kHz mono). Completes a three-step `af_heart` Kokoro distillation ladder on the board (`kokoro` 82M → `paradee` 7.88M → `chotu` 806K) and adds a genuinely long-form-capable, torch-free streaming CPU row (`chunk_size=8`, `lookahead=8`, single-digit-ms TTFA) in the sub-2M tier where `sanotts_heart_nano` and `pivo` both fail prompt 3. Default lens only (`langs={"en"}`, `cpu` only, no cloning; Apache 2.0 declared in YAML frontmatter + README, no standalone `LICENSE` file in the HF repo). See [known-issues.md](known-issues.md).

_Implemented & live (no longer queued):_ **NeuTTS Mini 1** (`neutts_mini`, [`neuphonic/neutts-mini-1`](https://huggingface.co/neuphonic/neutts-mini-1), added 2026-12-23). Successor line to NeuTTS Air/Nano, in its own venv. It passes every bar: a torch-free wheel for Windows, Linux and Apple silicon, one process, 22 stock voices plus cloning (`_PRESET_AND_CLONE`), nine languages and real streaming on CPU. The NeuTTS Open License 1.1 is free below $1M annual revenue and does not restrict publishing outputs. Claimed languages are `en`/`fr`/`es`, each benched on a native stock voice. The Neural Engine path on Apple silicon is a possible second row for a Mac pass. See [known-issues.md](known-issues.md).

- **[TinyTTS](https://github.com/Ampixa/sanoTTS#how-it-stacks-up)** (1.62M). *Untriaged candidate, surfaced 2026-09-05.* Appears in sanoTTS's own comparison table as the nearest competitor (SCOREQ 3.94 / DNS-SIG 3.62 — it edges sanoTTS on signal quality by 0.01) and is **not on our board**. Sits in the same newly-opened sub-2M tier. Worth its own triage pass once the sanoTTS rows are scored on Linux; skipped here only to keep this add to one family.

## Skipped (still excluded)

> **Linux-rig re-queue (2026-06-15):** Orpheus, CosyVoice 2/3, Step-Audio-TTS-3B and GLM-TTS below were skipped on the *Windows-primary* judgement (vLLM-Blackwell wall / Linux-only deps), not because they fail on Linux. They're now a ranked punch-list for the next Linux-3090 session — see [tasks.md](tasks.md) → "Linux-rig pass". Already migrated off this list the same way: `fish_s2`, `voxtral`, `higgs_v3`.

- **[Fish Audio S1-mini](https://huggingface.co/fishaudio/s1-mini)** (0.5B distilled S1). Small enough to fit in principle, but the S1 inference code lives at a specific mid-2025 *commit* (no tag) — pre-S2 branch's `v1.5.1` doesn't pair (different `firefly-gan-vq-*` filenames), and `v2.0.0-beta` is S2-only. Pinning to commit `781bf1cd` works, but pulls a heavy dep tree (lightning, wandb, gradio, faster_whisper, modelscope, funasr, `pyaudio`) and still needs the same 3-stage CLI subprocess wrapper. CC-BY-NC-SA license. Worth revisiting if the user wants the model specifically — the install path just doesn't pay for itself in a "fast comprehensive bench" context.
- **[Orpheus TTS](https://github.com/canopyai/Orpheus-TTS)** (Canopy Labs, 3B Llama-based). High-quality emotional/empathetic speech with ~200ms streaming latency, but the inference path is `pip install orpheus-speech` which depends on **vllm**. vllm has no first-party Windows wheel; community Windows wheels exist (SystemPanic, devnen) but the Blackwell-compatible one (5090 / sm_120) is pinned to vllm 0.20.0 + cu132 while Orpheus pins vllm 0.7.3 — version mismatch is unrecoverable without rebuilding from source. Linux/WSL or Mac (via LM Studio + GGUF) work, but this is a Windows-primary bench so Orpheus is out of scope here. Revisit on the Mac M4 Pro pass.
- **[CosyVoice 3](https://github.com/FunAudioLLM/CosyVoice)** (FunAudioLLM, Fun-CosyVoice3-0.5B-2512). High-quality multilingual cloning + 18 Chinese dialects, but installs as a source clone (no pip wheel) with a researcher-pinned `requirements.txt`: `torch==2.3.1` from a cu121 extra-index (incompatible with Blackwell sm_120 / 5090 — would need a post-install swap), `onnxruntime==1.18.0` pinned in a way uv resolves against a Linux-only CUDA wheel feed first, plus 40+ other exact-version pins (`gradio==5.4.0`, `lightning==2.2.4`, `openai-whisper==20231117`, `transformers==4.51.3`, `tensorrt-cu12` Linux-only). Same family of issue as fish-speech and Orpheus: not a clean cross-platform install. Doable with significant install-archaeology effort — revisit if/when the upstream ships a Windows-friendly requirements set.
- **[Higgs-Audio v3 TTS](https://huggingface.co/bosonai/higgs-audio-v3-tts-4b)** (Boson AI, ~4B). **Reclassified 2026-06-04 from skipped to INCLUDED as the harness's first server-backed model (Linux-3090).** Background: v2 (`bosonai/higgs-audio-v2-generation-3B-base`) stayed blocked because the installable `boson_multimodal` package only registers the v1 `HiggsAudioModel` arch, and the v2 DualFFN weights won't load into it. v3 doesn't fix that in-process either — the v3 checkpoint ships only `config.json` + `tokenizer.*` + `model.safetensors` (no `modeling_*.py`, no `auto_map`), the `higgs_multimodal_qwen3` class isn't in stock transformers, and raw `.generate()` would emit audio *tokens* that still need the Higgs tokenizer decoder. So there is no single-process Python path. The one supported path is a Docker container running `sgl-omni serve` exposing OpenAI-style HTTP `/v1/audio/speech`; the runner (`runners/higgs_v3_runner.py`) is a thin HTTP client. Tym OK'd relaxing the old "no Docker / no server" rule for this on Linux (2026-06-04). 24 kHz, 100 languages, zero-shot in-context cloning. License = "Boson Higgs Audio v3 Research and Non-Commercial License" — explicitly permits non-production benchmarking/evaluation by commercial entities and publication of benchmark outputs / sample clips in non-commercial repos (passes the redistribution bar). HF-gated download (accept terms + HF_TOKEN). Linux-only / CUDA-only; see [known-issues.md](known-issues.md) for the server-standup gotcha. The v2 entry stays unregistered (no v2 class in the package); v3 supersedes it.
- **[Voxtral 4B TTS](https://huggingface.co/mistralai/Voxtral-4B-TTS-2603)** (Mistral AI, 4B, 9 langs, 20 preset voices). Same vLLM-on-Windows-Blackwell wall as Orpheus: the HF model card declares `library_name: "vllm"` and the file layout is Mistral's custom format (`consolidated.safetensors`, `params.json`, `tekken.json`) — no `config.json` / `tokenizer.json`, so `transformers.AutoModel` can't load it at all. Inference is only documented via vLLM-Omni (vllm >= 0.18.0). Linux/WSL would work, and there's a community MLX port for Mac (`jason1966/Voxtral-TTS-MLX`), but the Windows-primary bench is out of scope. Revisit on the Mac M4 Pro pass via the MLX port, or when a Linux/WSL pass is added.
- **[Step-Audio-TTS-3B](https://huggingface.co/stepfun-ai/Step-Audio-TTS-3B)** (StepFun AI, 3.5B). Two blockers stacked: (1) bundles Linux-only compiled C++ extensions (`lib/liboptimus_ths-torch2.X-cu12X.cpython-310-x86_64-linux-gnu.so`) that `modeling_step1.py` imports at runtime via `trust_remote_code` — no Windows or Mac equivalents shipped. (2) The upstream github repo linked from the model card (`stepfun-ai/Step-Audio`) returns 404 — appears abandoned/renamed. The successor (`stepfun-ai/Step-Audio2`) is a different project (audio understanding LLM, not TTS). With no current install docs and Linux-only native deps, this is effectively a Linux-only model. Revisit on a Linux/WSL pass, or if StepFun publishes a cross-platform inference path.
- **[Ming-omni-tts-16.8B-A3B](https://huggingface.co/inclusionAI/Ming-omni-tts-16.8B-A3B)** (inclusionAI / Ant Group, 16.8B MoE / ~3B active). Unified speech+sound+music generator (custom `bailingmm` arch — `BailingMMNativeForConditionalGeneration`, 12.5 Hz continuous tokenizer + DiT-AR head) with zero-shot cloning, 100+ preset voices, and natural-language voice design. License is **MIT** (passes the redistribution bar), but it fails the fleet on **size**: upstream tests only on **H800-80GB / H20-96GB**, and the 16.8B bf16 weights alone are ~33 GB — over the 5090 (32 GB), the 3090 (24 GB), and the Mac (16 GB), with no quantized checkpoint shipped. Install is a source-clone `requirements.txt` or Docker (`yongjielv/ming_uniaudio:v1.1`); vLLM is an unchecked upstream TODO, and it's a custom `trust_remote_code` omni stack rather than a clean TTS class. Value-add is also China-centric (Cantonese 93%, all-zh evals vs CosyVoice3 / Qwen3-TTS); English is supported (VCTK 44.1 kHz eval + English demo) but isn't the headline. **The bench-viable entry point in this family is the 0.5B sibling** ([Ming-omni-tts-0.5B](https://huggingface.co/inclusionAI/Ming-omni-tts-0.5B)) — same MIT family, English-supported, cloning + presets + description control, fits every rig; it would be a Linux-first add (same custom-repo/Docker install, à la higgs_v3). Revisit the 16.8B only with a working low-bit quantization, or pursue the 0.5B instead. **Superseded 2026-10-20:** the next generation, Ming-3.0-tts (MIT), shipped a 0.5B and a 7.9B-A1.3B "tiny" MoE. The 0.5B is benched as `ming`. Tiny is queued as a Linux-only row: its reference env pins torch 2.7.1+cu118, which does not run on the 5090.
- **[Qwen-Audio-3.0-TTS](https://funaudiollm.github.io/qwen-audio-3.0-tts/)** (Qwen Audio / Token Foundry, Alibaba — demo+paper page, 2026-07). **Closed. No weights, no code, no HF checkpoint** (HF API search for `Qwen-Audio-3` / `Qwen3-Audio` returns nothing from the `Qwen` org as of 2026-07-20); the served tier `Qwen-Audio-3.0-TTS-Plus` is API-only via Alibaba and currently **#1 on the Artificial Analysis Speech Arena provider-voice leaderboard** (Elo ~1236, narrowly over Simba 3.2 ~1234) at a slow 16 chars/s. Fails the open/redistribution bar → **not a bench row**. Logged because it is the *closed ceiling* our open rows are measured against, and because its design notes are the roadmap for the family we already track: 12.5 Hz supervised low-frame-rate tokenizer (same lineage as our `qwentts` = Qwen3-TTS-12Hz), five-stage progressive LM+FM training with RL on both, free-style natural-language instruction control **plus 86 fine-grained inline tags** (phrase/word-level expressive transitions + non-verbal laughter/breath/cough/sigh), 16 languages, 20 Chinese dialect regions, one-pass long-form to 3 minutes, and explicit robustness to noisy/reverberant/telephone-band reference prompts. Demo page benchmarks itself only against **CosyVoice 3.0-0.5B / 1.5B** (same FunAudioLLM lab) on SEED-TTS-Eval + CV3-Eval — i.e. it is the CosyVoice line's successor, not the open Qwen3-TTS line's. **Watch item:** if a distilled open sibling ships (the pattern CosyVoice 3.0-0.5B set), it slots straight into the existing `qwentts` runner shape and would be a top-priority add — the current open `qwentts` row is sub-realtime (0.6× RTFx on the 5090) and its Base variant has *no* instruction control, which is exactly the gap this system closes. Also relevant to [expressive-control.md](expressive-control.md): its 86-tag scheme is the richest inline-tag vocabulary published to date (vs MOSS-TTS v1.5's 31, Maya1's ~20).

> **Surfaced 2026-07-06 from the r/LocalTextToSpeech "My TTS list of 2026" thread** ([post](https://old.reddit.com/r/LocalTextToSpeech/comments/1u3kxxx/)). Diffed the OP's 25 local models against the registry: 21 already tracked, the cloud section (19 entries) is out of scope, and the two genuinely un-triaged open candidates are below. (The thread's headline "Demodokos Foundry" — scored 9.5/10.5 as "best in list" while the OP steers commenters to buy its Pro license — is a closed, commercial, Windows+Nvidia-only product a leaderboard-builder in the same thread flagged as an almost-certain Qwen3-TTS wrapper; it fails the open/redistribution bar and is not logged.)

- **[GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS)** (RVC-Boss, MIT). Heavily-used open few-shot voice cloner (zero-shot from ~5 s, few-shot fine-tune from ~1 min; zh/en/ja/ko/yue). **The one real gap** the Reddit list surfaced — nothing in the current 55 derives from it. Blocker is the install/interface shape, not licensing: the primary interface is a Gradio WebUI + `api_v2.py` HTTP server (two-stage GPT + SoVITS pipeline), not a clean pip/CLI, and it ships a heavy dep tree (funasr, cn2an, pytorch-lightning, a bundled integrated Windows package). To fit the runner protocol it needs either a server-backed runner (thin HTTP client à la `higgs_v3`) or a subprocess wrapper around the two stages. Needs an install-archaeology triage before committing — worth it given how common it is in the open-cloner ecosystem.
- **[Spark-TTS](https://github.com/SparkAudio/Spark-TTS)** (SparkAudio, `Spark-TTS-0.5B`, Qwen2.5-0.5B + BiCodec, Apache-2.0 code — verify weight license). Zero-shot cloning + voice *creation* with discrete attribute control (gender / pitch / speed), 16 kHz. **Low marginal value: its lineage is already on the board.** The bench already tracks **MiraTTS** (`miratts`), which inherits Spark's BiCodec (as "FastBiCodec") and the exact `very_low → very_high` attribute-control scheme, at **48 kHz** (FlashSR upsample) vs Spark's 16 kHz. So adding vanilla Spark-TTS would be a family-completeness / reference-point row that overlaps a model we already have at a higher sample rate — add only if the canonical checkpoint is wanted for lineage comparison, not to fill a gap.
- **[VieNeu-TTS v3 Turbo](https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo)** (Phạm Nguyễn Ngọc Bảo, Apache-2.0, 48 kHz, trained from scratch on ~10k h English–Vietnamese). Skipped 2026-07-20 — **not on install friction; it passes all four inclusion bars cleanly.** `pip install vieneu`, clean `from vieneu import Vieneu` API, **CPU runs torch-free via ONNX** (GPU auto-switches to PyTorch), Apache-2.0, 48 kHz (meets the SR preference), zero-shot cloning from a 3–5 s reference **plus** built-in multi-speaker default voices — so it would fill *both* lenses — and **274k downloads**, far above most rows we track. Also worth noting the name is misleading: v1 *was* a Vietnamese fine-tune of `neuphonic/neutts-air` (our `neutts_air`), but **v3 Turbo is an original architecture trained from scratch and is explicitly not a fine-tune**, so there's no overlap with the NeuTTS rows. **Why skipped anyway: the niche is already occupied by a model with better English.** [MOSS-TTS-Nano](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Nano) (`moss_tts_nano`, 100M) is already on the board at the same 48 kHz, same Apache-2.0, same CPU-capable zero-shot cloning — and is English-native (zh+en) rather than Vietnamese-first. The kicker: VieNeu's codec **is** `MOSS-Audio-Tokenizer-Nano`, the same OpenMOSS 48 kHz codec, so this would add a Vietnamese-first model built on the same codec as an English-native model we already have. The board also already carries 14 CPU-capable cloners and 6 models at ≥48 kHz, so neither axis is a gap. English is a co-training language here, not the headline (default voice "Bình An", emotion cues `[cười]` / `[thở dài]`, entirely Vietnamese-facing docs) — on an English-centric listening bench it would risk losing comparisons for language reasons rather than quality reasons, the same trap as [Trendyol-TTS](https://huggingface.co/Trendyol/Trendyol-TTS). No French → would be `multilingual=False`. **This is a good model, just not for this board** — it's an obvious add to a Vietnamese/SEA-focused bench. **Revisit if** multilingual or Vietnamese coverage becomes a bench goal, or if a head-to-head shows its English beating `moss_tts_nano` (the only cheap test: `pip install vieneu`, generate the English canonical prompts, compare by ear + UTMOS).

> **Surfaced 2026-07-21 from the [mahimairaja/tts](https://github.com/mahimairaja/tts) "Awesome TTS" list.** Diffed its ~20 open-model entries against the registry: nearly all already tracked or triaged (GPT-SoVITS, Fish S1-mini, CosyVoice 2, Spark-TTS, Orpheus already logged above/below; StyleTTS 2 / Parler / IndexTTS-2 / OpenVoice / F5 / Kokoro / Piper / Melo / Kitten / Sesame / Chatterbox / XTTS all live). Three were un-triaged: **Zonos2** (queued to add, see above), **MaskGCT** (below), and a phantom **"Dia 2"** (below). Everything else on the list is cloud/closed providers or non-model resources (datasets, eval harnesses, blogs), out of scope.

- **[MaskGCT](https://huggingface.co/amphion/MaskGCT)** (Amphion, `amphion/MaskGCT`, CC-BY-NC-4.0, NeurIPS 2024). A genuinely novel architecture for this board — a **non-autoregressive Masked Generative Codec Transformer** (masked-token infilling à la MaskGIT applied to speech codecs, with **no text↔speech forced alignment and no duration predictor**), zero-shot cloning, 6 languages incl. **French** (rare here). License is fine (CC-BY-NC — same bar as our `echo` / `f5tts` / `fish` / `voxtral` rows; benchmark-output redistribution OK). **Skipped 2026-07-21 on install cost, not fit.** There is no pip wheel: inference hand-assembles a **6-component stack** — w2v-bert-2.0 semantic model + semantic codec + acoustic codec + T2S model + two S2A models (1-layer + full) — wired from Amphion-monorepo config paths (`./models/tts/maskgct/config/maskgct.json`), so a clean self-contained venv means either vendoring the MaskGCT subtree out of Amphion or cloning the whole toolkit, **plus** a wrapper to collapse the multi-stage graph into one `text in → wav out` process. CUDA-oriented, 24 kHz output (below the 48 kHz preference). Fits every CUDA rig on size. **Verdict: high-effort architecture-diversity add, not a quick win** — revisit if we want the masked-codec family represented, or if Amphion ships a packaged MaskGCT entry point. Contrast **Zonos2**, which delivers a comparable-tier modern model for ~1/5 the install work.
- **"Dia 2" (phantom, not a gap)** — the awesome-tts list claims Dia is "now extended by the Dia 2 family," but the live [`nari-labs/dia`](https://github.com/nari-labs/dia) repo is still the **1.6B Dia we already track** as `dia` (`[S1]`/`[S2]` dialogue tags, non-verbals, `voice_clone.py`, ~4.4 GB bf16, 44.1 kHz), now just installable via HF `transformers`. No distinct open Dia-2 checkpoint surfaced under nari-labs as of 2026-07-21. **Not a gap** — collapses into the existing `dia` row. Re-check only if a separately-weighted Dia 2 checkpoint actually ships.

> **Surfaced 2026-10-27 (Tym linked the [LFM3 collection](https://huggingface.co/collections/LiquidAI/lfm3)).** Seven checkpoints; only two emit speech. [LFM3-Audio-2B](https://huggingface.co/LiquidAI/LFM3-Audio-2B) became the `lfm3_audio` row (see README). The other speech model is skipped below; the five text / vision / decision models (LFM3-1.7B, -1.7B-Base, -VL-2B, d1-2B, d1-Omni-2B) are wrong modality.

- **[LFM3-Omni-2B](https://huggingface.co/LiquidAI/LFM3-Omni-2B)** (Liquid AI, 2.17B, LFM Open v1.0). Skipped 2026-10-27. It is LFM3-Audio-2B plus a vision encoder: same LFM3-1.7B backbone, same LiquidCodec, same 18 speech locales, same `Perform TTS in <language> using a <gender> voice.` interface, and Liquid's own English-TTS UTMOSv2 is a wash (3.80 vs Audio's 3.83). The one real difference is the speech head (Omni drives the codec through a depthformer; Audio-2B predicts audio tokens in parallel), which is a speech-head comparison, not a new capability for a TTS board — and the extra vision params are dead weight in TTS mode. **Revisit** if the two heads turn out to sound clearly different by ear, or if Omni gains a voice-cloning path Audio-2B lacks.

> **Surfaced 2026-08-04 (Tym sent two HF links, "is this for us?").** One became a row, one didn't. The added pair is [Audio8 TTS Preview 0.6B](https://huggingface.co/Audio8/Audio8-TTS-Preview-0.6b) + its ScrappyLabs compiled fastpath — see the README table. The skip is below.

- **[Gepard 1.0](https://huggingface.co/nineninesix/gepard-1.0)** (nineninesix.ai, 555.7M — Qwen3.5 14-layer backbone + NVIDIA NeMo NanoCodec, Apache-2.0). Skipped 2026-08-04. Licensing is fine (Apache-2.0; the codec's NVIDIA Open Model License is the same one `magpie` already ships under), it fits every rig, and it has real traction (10.6k downloads/month). **Skipped on its own published numbers plus an install shape we can't run at full speed.** (1) **Speaker similarity is outside the field.** Its card's seed-tts-eval table reports **SIM 0.585** against VoxCPM2 0.867 / OmniVoice 0.848 / Qwen3-TTS 0.833 / Chatterbox 0.796 / Fish-S2 0.789 — 0.20 below the next-worst. For a zero-shot cloner that is the product, and it would land near the bottom of our cloning lens. WER 0.036 is also 2nd-worst in its own table. (2) **Its four "wins" are one metric with four heads.** NISQA-MOS, NOI, COL and DIS are all outputs of the same NISQA predictor (noisiness / coloration / discontinuity are its sub-dimensions), so "leads 4 of 7 columns" is "leads on NISQA" — while the independent naturalness proxy in the same table, UTMOS 2.64, is mid-pack, below Qwen3-TTS, Fish-S2 and Chatterbox. Two naturalness metrics disagreeing argues for less confidence, not more. (3) **The axis it actually wins, we can't measure.** It is a streaming-latency play, and the card states plainly that the real-time numbers come from the [gepard-vllm](https://github.com/nineninesix-ai/gepard-vllm) path while "the reference PyTorch runner… isn't tuned for throughput." vLLM is the wall that already sank Orpheus and Voxtral on Windows; the reference [gepard-inference](https://github.com/nineninesix-ai/gepard-inference) stack is an HTTP server + client (CUDA + Python 3.12), so it's also a bar-#3 question. We'd install the slow path and publish speed numbers that undersell the model on its only competitive axis — worse than not adding it. 22.05 kHz (bottom of the range, against the 48 kHz preference); EN/ES/PT/NL + 5 English accents. **Revisit** as a Linux-3090 server-backed row (the `higgs_v3` pattern) where the vLLM path is real, or if a streaming/TTFA lens is added to the board.

> **Surfaced 2026-08-25 (Tym: "new model have dropped that we need to add Breeze TTS 2").** Triaged the same day it shipped. Installed and smoke-benched on Win-5090; **held before publishing** on a license clause, with the measurements below. Not a skip on quality — a blocked add awaiting a scope call.

- **[Breeze TTS 2](https://huggingface.co/BreezeBlue/Breeze-TTS-2)** (BreezeBlue / RESONIA, INC., 3.466B, released 2026-08-25). **Installed, runs, held from publish 2026-08-25.** Not MediaTek's Breeze/BreezyVoice — unrelated org, pure name collision (the MediaTek family is Traditional-Chinese ASR/LLM; note this in any display name). CSM-shaped: Qwen3 `llama-1B`-flavor backbone + `llama-100M` depth decoder, 16 codebooks over **kyutai/mimi @ 12.5 Hz → 24 kHz** out. Three modes: voice **clone** (ref wav + exact transcript), voice **design** (natural-language instruction, no ref), voice **direction** (ref + instruction), plus inline vocal events (`(laugh)` / `[笑]`). en+zh → `multilingual=False` (prompt 5 completes but French is not a supported language; "it produced audio" is not evidence of support). Code Apache-2.0 ([breezeblue-ai/breeze-tts](https://github.com/breezeblue-ai/breeze-tts), pinned `ca632ce`); weights under the BreezeBlue Research and Non-Commercial License.

  **Install passes cleanly, and it is NOT Linux-only.** Upstream's README says Linux, but nothing in the eager path requires it: `requirements.txt` is short and wheel-only (torch, torchaudio, `qwen-tts==0.1.1` (pure-python, Apache-2.0), `transformers==4.57.3` exact, soundfile, fastapi), **no vLLM and no flash-attn** — flash-attn lives only in the optional Docker image. Two gotchas, both fixed: (1) `load_runtime(device=...)` calls `torch.cuda.set_device`, so it needs an **indexed** `cuda:0`; bare `"cuda"` raises. (2) The real Windows blocker — the checkpoint pins `text_encoder_config.preferred_attn_implementation="flash_attention_2"` and `breeze.py` applies that to the T5Gemma2 text encoder **regardless of the top-level `attn_implementation="eager"`**, so loading dies with an ImportError for a package that has no Windows wheel. Fix: load `BreezeConfig`, set that field to `"sdpa"`, pass `config=` into `from_pretrained` — `t5gemma2_compat.py` dispatches non-flash impls through `ALL_ATTENTION_FUNCTIONS`, so sdpa is an equivalent substitute. **CUDA-only regardless of OS:** `FastBreezeStreamingRuntime.__init__` hard-raises `RuntimeError("fast streaming requires a CUDA device")` (`models/fast_streaming.py:192`) even with `fast_all=False`, so there is no CPU row to claim — `["cuda"]` only.

  **Measured (Win-5090, eager, bf16, canonical prompts).** 24 kHz confirmed. All prompts complete; cap is generous (`infer.py` uses `max_new_tokens=1500` = 120 s @12.5 fps; longest measured 221 frames ≈ 17.7 s, so even the `generation_config` default of 750 = 60 s would not truncate). Warm **RTFx ~0.46× (sub-realtime)**, TTFA ~365–460 ms warm / ~3.4 s cold. It genuinely streams (`iter_audio_chunks`), so TTFA is a real time-to-first-chunk, not a copy of `gen_s`. Three consecutive identical runs gave bit-stable `audio_s` (5.28 s ×3) — **no warm-state leak**; the `Residual tail decode detected` warning is an end-of-request notice, and `iter_audio_chunks` already does `open_request(reset=True)` + `close_request` in a `finally` (`fast_streaming.py:757,942`). A runner should still use a unique `request_id` per run and close the generator.

  **Why it is held — the lens has no clean home.** Cloning is genuinely strong: against `chris_hemsworth_15s.wav` the clone matches the reference at **ΔF0 2.3 Hz / LTAS-cos 0.982**, better than most of the board. But the **no-reference path has no stable voice.** With the default instruction ("Speak clearly and naturally.") and a pinned seed, median F0 wanders **114.6 → 215.1 Hz across prompts 1–5** — a different speaker, sometimes a different apparent sex, per prompt. Pinning a *specific* Maya1-style description + `--cfg-scale 4` helps a lot and makes identity **seed-stable** (ΔF0 0.8–4.5 Hz across seeds), but across prompts it still drifts more than any shipped default row:

  | row | medF0 range across p1–p4 | max pairwise ΔF0 | LTAS-cos min / mean |
  | --- | --- | --- | --- |
  | `maya1` (the board's other voice-design row) | 97.5–106.3 Hz (8.8) | 8.8 Hz | 0.952 / 0.966 |
  | `kokoro` (true preset anchor) | 197.2–207.7 Hz (10.5) | 10.5 Hz | 0.973 / 0.982 |
  | `melotts` (loosest shipped preset) | 234.5–264.8 Hz (30.2) | 30.2 Hz | 0.867 / 0.932 |
  | **`breeze_tts2` (pinned instruction, cfg 4)** | **98.6–136.3 Hz (37.7)** | **37.7 Hz** | **0.781 / 0.867** |

  So it does not clear the Default board's bar even at its best, and `NO_PRESET_VOICE` (cloning board) is where it belongs on behaviour. **That is exactly the path the license closes.** §4 explicitly permits publishing "benchmark results, and illustrative samples … in … repositories, or non-monetized demonstrations" with acknowledgment — the redistribution bar passes. But **§5(c)/(d) prohibit using the model to "clone, simulate, imitate, or impersonate a real person's voice … without that person's explicit and legally sufficient consent"**, and prohibit submitting reference audio you lack rights to, **with no research carve-out** (unlike `higgs_v3`, whose license affirmatively blesses non-production benchmarking of exactly this kind). Since `NO_PRESET_VOICE` models publish a **house reference clone as their default clip**, there is no cloning-board configuration that avoids the prohibited act. Two independent reviews (Codex, Grok) reached this reading separately.

  **The one shippable-today shape, if a row is wanted anyway: a `SPEED_ONLY` row.** Register it like `maya1` — `can_clone=False` with a pinned `DEFAULT_VOICE_DESC` — and `harness.py:376` skips the cloning lens outright, so **no reference audio is ever fed to the model and the §5(c) act never happens**. Then add it to `publish.py`'s `SPEED_ONLY` (mirrored in `arena/build_manifest.py`), which drops it from `_ok_models` → no Listen clips, no Scores row, no Arena vote — only the Speed hub, which reads CSV directly. That publishes the model on the one axis it is actually about (latency/RTF) while making no voice-quality claim the 37.7 Hz drift can't support. **Cost:** `can_clone=False` understates a model whose headline feature *is* cloning, and the row carries no audio a reader can check — so it is a defensible half-row, not the real one. Prefer it over a Default-board row; prefer the hold over both unless the speed number is wanted now.

  **Revisit when any one of these is true:** (a) the cloning lens moves to a consent-clean reference — a voice Tym owns or a demonstrably synthetic one — which would unblock this and every future model under a §5(c)-style license (note SIM is only comparable within one reference, so this means re-running the cloning board, not just Breeze); (b) a **streaming/TTFA lens** is added, which is this model's actual headline axis (the card *claims* <40 ms TTFA and 0.32 RTF on H100 with `--fast-all`, and separately claims #1 open-weight on the Artificial Analysis TTS Elo — none of that is independently verified here; our own measurement is 0.46× RTFx / ~365 ms warm TTFA eager on a 5090) and the one our current speed column understates — the `--fast-all` CUDA-graph/compile path is in-repo and installable, so unlike [Gepard](#) the fast row is measurable here, and the `audio8` base+fastpath pairing would apply; or (c) upstream relicenses. The venv, pinned clone and weights are already on Win-5090, so a green light is a runner + registries away, not a reinstall.

> **Surfaced 2026-08-27 from r/LocalLLaMA (Tym: "is this new model to add?").** [Sopro V2 Turbo](https://huggingface.co/samuel-vitorino/sopro-v2-turbo) (120M, Apache-2.0 code *and* weights, en/pt/fr/de, 24 kHz) — **added**, not skipped. Passed all four bars: `pip install sopro` with 7 wheel-only deps (no transformers/vLLM/flash-attn), a clean `SoproTTS.from_pretrained().synthesize()` API, Apache-2.0, and real value — Seed-TTS test-en WER 1.65 / SIM 0.651 at 120M beats F5-TTS (336M) and CosyVoice 3 on intelligibility while keeping SIM inside the field (unlike gepard's 0.585). Registered as the engine pair `sopro` + `sopro_streaming`; see the README table and [known-issues.md](known-issues.md).

- **[Pocket-TTS 24L](https://github.com/kyutai-labs/pocket-tts)** (`english_2026-04_24l`, 336M) — *skipped 2026-09-05, benched then dropped.* Surfaced while re-benching `pocket` to v3.1.0; the 24-layer English variant arrived in v3.0.0 and is a genuine second checkpoint (`@49252265`), not an engine flag. It was fully benched on both lenses (12/12 cells, zero failures, all clips health-clean) and auditioned against the 16-layer row before the call. **Dropped on cost, not correctness:** 336M params against 109.5M — the same size as `french_24l`, so "_24l" is a uniformly larger architecture, not merely a deeper one — for **1.62× warm RTFx against the base row's 4.90× (3× slower to generate)** — both medians over the same scratch run, the like-for-like basis, since 24L was never published and so has no board figure; do not compare that 1.62× against the board's 4.40× for `pocket`, which is a different aggregate, plus ~16% longer delivery for identical text (18.83 s vs 16.21 s on canonical prompt 3). By ear the quality gain did not price that in. Note it is English-only for our purposes: the non-English `*_24l` configs are the very models the base `pocket` row already uses for fr/de/it/pt/es, so a multilingual 24L row would have duplicated that audio and made the 16l-vs-24l delta unattributable. **Revisit if** upstream closes the speed gap (a distilled or quantized 24L), or if the Scores lens shows the base `pocket` row lagging on UTMOS/WER by a margin that 3× the compute would plausibly recover. The runner keeps the plumbing — `VARIANT_EN_CONFIG` in `runners/pocket_runner.py` maps `--variant 24l` to the config — so revisiting is one harness row, not a re-implementation.

- **Pocket-TTS `_refl` variants** — *skipped 2026-10-20.* They are fine-tuned on UTMOS plus a CTC ASR loss, so they would inflate the board's own UTMOS/WER. Skip any checkpoint trained on a metric the board reports.

- **[GrainSpeech](https://github.com/lab-emi/GrainSpeech)** (264.8K acoustic params, Apache-2.0, en-only, 22.05 kHz, preset-only) — *skipped 2026-09-17, triaged from a bare link.* An EfficientSpeech-derived FastSpeech2-lineage **acoustic model** (phonemes → mel) plus a bundled HiFi-GAN v2; paper [arXiv 2609.18856](https://arxiv.org/abs/2609.18856), repo created 2026-09-11. Two claimed contributions: a fixed-receptive-field conv encoder (deliberately *less* phoneme context) and an anti-oversmoothing Mel loss (L1 + SSIM + gradient-variance). **Passes three of the four bars easily** — Apache-2.0 (LJSpeech is public domain, HiFi-GAN MIT, so outputs are redistributable), a plain `pip install -r requirements.txt` with no `transformers` and no `trust_remote_code`, and a 4.86 MB checkpoint committed directly in-repo with no gating or LFS. CPU inference is a first-class path. It fails on **value**, for two reasons that each look like a differentiator until you check them.

  **The headline size is half the stack.** "264.8K parameters" counts the acoustic model only. The released checkpoint is 4,863,403 bytes; at fp32 weights-only that is ~1.216M params, which closes exactly as 264.8K acoustic + HiFi-GAN v2 (~0.92M). The shipped inference stack is therefore **~1.2M params / 4.86 MB**, against `sanotts_heart_nano`'s **294,279 params / 337 KB full-stack** (pure numpy, no separate vocoder) — roughly 4× the parameters and 14× the disk. It is **not** a new size floor, and if it is ever added the Params cell must carry the full stack, not the card's number ([[param-count-sourcing]] again — the same trap as Inflect Nano).

  **The long-form niche is already occupied.** The strongest remaining case was "a tiny model that survives canonical prompt 3", which `sanotts_heart_nano` cannot (207-token frontend cap we deliberately do not patch). But `sanotts_amy` already sits there: 1.46M, 22.05 kHz, **uncapped**, 4 scored cells to heart-nano's 3, UTMOS **3.821**. GrainSpeech's own demo manifest reports UTMOS **3.803** (128-utterance mean on its LJSpeech test text). Same size class, same sample rate, same long-form capability, same quality tier, same language, same preset-only lens — there is no axis the board displays on which the two rows would differ.

  **Its "compare all models" page is an ablation, not a bake-off.** 12 variants + one ground-truth recording × 5 shared LJSpeech utterances = the 65 WAVs, and per its own manifest every variant shares the *identical* HiFi-GAN v2 vocoder. The entries are its own loss/encoder ablations and its parent EfficientSpeech (`es0` = EfficientSpeech-Tiny, `es117` = GrainSpeech). No real-world TTS system appears in that list, so the Gepard rule applies: none of the headline wins are against anything on this board. Also single-speaker LJSpeech with no cloning, and 22.05 kHz is below both our 48 kHz preference and heart-nano's 24 kHz.

  **Revisit if** a multi-speaker or ≥24 kHz checkpoint ships; or a released full-stack size lands materially below 337 KB; or the L1+SSIM+GVar loss is applied to a checkpoint that is not LJSpeech-bound. The anti-oversmoothing Mel loss is the transferable idea here — the row is not. Note the architecture *is* immune to the generation-cap trap (non-autoregressive with a duration predictor, so prompt 3 is safe on length); that was never in doubt and is not sufficient on its own.

> **Interspeech 2026 sweep (2026-10-05, Tym: "anything interesting here?" on the [ISCA archive](https://www.isca-archive.org/interspeech_2026/)).** 1,383 papers; ~100 match TTS / speech-synthesis titles. Already on the board from this set: OmniVoice (`zhu26e`) and Magpie (`ghosh26f` MagpieTTS-LF is an inference-time long-form method on the existing checkpoint, not a new one). Four had code + a checkpoint (or a promised one) and are logged below; all four are **skipped 2026-10-05, triaged from repo/HF metadata and abstracts only — nothing installed, no samples heard**. The common reason: every one is an efficiency or method paper whose abstract compares only against its own ablations or "robust baselines", never against an open model on this board, so none brings a quality claim we could test.

- **[FlashTTS](https://github.com/ASLP-lab/FlashTTS)** (ASLP-lab / NWPU, Interspeech `xie26b`, [arXiv 2606.09141](https://arxiv.org/abs/2606.09141)) — *deferred*. The best fit of the four: Apache-2.0 code, real inference code (99 `.py` files, `examples/inference.py`, a `FlashTTS(model_dir, ...)` API), streaming zero-shot cloning, en + zh. It is a **CosyVoice-family derivative** (`from cosyvoice.cli.cosyvoice import FlashTTS`, `cosyvoice2*.yaml` config) that adds a lagged multi-track streaming LLM, MTP, and a 2-NFE X-pred mean-flow decoder; headline is **325 ms first-packet latency** on a 4090. **Blocker: the checkpoint repo `ASLP-lab/FlashTTS` on HF returns 401** — private or not yet uploaded. **Revisit when** the weights go public; it would then be a speed-axis row next to our `cosyvoice` (CosyVoice 3) row, and the pair would make the latency delta attributable. Not to be confused with `HuiResearch/FlashTTS` (614★), an unrelated SparkTTS/Orpheus serving wrapper.
- **[CTC-TTS](https://github.com/thu-spmi/CTC-TTS)** (THU-SPMI, `liu26e`, [arXiv 2602.19574](https://arxiv.org/abs/2602.19574)) — *skipped*. Code + Apache-2.0 weights ([`cri6/CTC-TTS`](https://huggingface.co/cri6/CTC-TTS), 5.4 GB, `-L` and `-F` variants, single- and multi-speaker). The contribution is **alignment for dual-streaming** (a CTC aligner replacing MFA, bi-word interleaving), and the abstract claims wins only over fixed-ratio interleaving and MFA baselines. Install leans on `flash-attn` (version-sensitive, painful on Windows) and a WavTokenizer stack. **Revisit if** a streaming/TTFA lens is added (its actual axis) or independent numbers put it near the board's cloners.
- **[DiFlow-TTS](https://github.com/Fsoft-AIC/DiFlowTTS)** (FPT AI, `nguyen26d`, [arXiv 2509.09631](https://arxiv.org/abs/2509.09631)) — *skipped*. Code + Apache-2.0 checkpoint ([`Fsoft-AIC/DiFlowTTS`](https://huggingface.co/Fsoft-AIC/DiFlowTTS), 2.3 GB, plus Amphion's FACodec). Discrete flow matching over factorized prosody/acoustic tokens. **Trained on 470 h of LibriTTS only**, and its own README warns of "predominantly neutral speech" — a research-scale model against cloners trained on 10⁴–10⁵ h. **Revisit if** a larger-data checkpoint ships.
- **[MamTra](https://github.com/kaistmm/mamtra_inference)** (KAIST, `nguyen26c`, [arXiv 2603.12342](https://arxiv.org/abs/2603.12342)) — *skipped*. Hybrid Mamba-Transformer distilled from **CosyVoice 2** (the HF bundle ships `CosyVoice-BlankEN` + `cosyvoice2.yaml`); claims up to 34% less inference VRAM "without compromising fidelity" — i.e. CosyVoice-level quality at best. Weights at [`blueskyheaven/mamtra11`](https://huggingface.co/blueskyheaven/mamtra11) (7.4 GB) but **no licence on repo or weights** — fails the redistribution bar outright. Also Python 3.10-only (CosyVoice's `ttsfrd`) plus `mamba`/`causal_conv1d`, which are Linux-leaning. **Revisit if** a licence lands.

  Also worth knowing from the same archive, for the **arena/scoring** side rather than as rows: `valentinibotinhao26` (active sampling strategies for pairwise speech-synthesis comparisons — the arena's matchup-selection problem), `anand26b` (large-scale pairwise TTS preference analysis), and `miniconi26` (TDScore — a synthetic-speech quality predictor learned from TTS training dynamics without human labels; adjacent to the parked NAQ work).

> **Surfaced 2026-12-04 (Tym sent the HF link, "should we add this model or no?").** Triaged from HF
> metadata, the `Manifestro/caesura` source, and [arXiv:2612.05410](https://arxiv.org/abs/2612.05410)
> — nothing installed. Tym confirmed by ear ("it doesnt sound good") and called skip.

- **[Caesura 0.6B](https://huggingface.co/manifestro/caesura-0.6B)** (Manifestro, ~620M LM +
  `kyutai/mimi` codec, Apache-2.0 code & weights; Mimi CC-BY-4.0, GPT-2 tokenizer MIT, released
  2026-12-03, `caesura-tts` 0.1.1). **Skipped 2026-12-04 on value and audio quality.** Passes bars
  1–3 cleanly: `pip install caesura-tts` with 6 pure wheel deps (no vLLM, no flash-attn, no
  `trust_remote_code`), ungated ~2.49 GB fp32 checkpoint (`caesura.pt`, note `torch.load(...,
  weights_only=False)`), and a single-process
  `Caesura.from_checkpoint("caesura.pt", voice="voice.wav").say(text, level=1)` API. Its genuinely
  novel angle is text-free conversational pretraining (~96k h) followed by spontaneous-speech
  fine-tuning (~7k h), giving a single `level` dial (0 calm / 1 lively / 2 very lively) with CFG
  guidance that inserts fillers (*um*), pauses, and restarts without inline tags.
  **Why skipped:**
  1. **Narrow-band audio resampled into a 24 kHz container.** Paper §4.2 and §7 state that both
     reading-stage sources are 16 kHz audio (≤ 8 kHz bandwidth) resampled to 24 kHz for Mimi
     without restoring the upper band, and most pretraining audio likewise has no content above
     8 kHz. Separately, the 24 kHz output sample rate sits below our 48 kHz preference. Paper §5.6
     reports UTMOS **3.81** at the released default (`level=1, g=3`) and **3.74–3.89** across all
     levels and guidance settings (HF card: 3.74 / 3.81 / 3.82 at `g=3`), placing the default
     below the lower quartile of the 64 scored models on the published Local Default board
     (`publish.py` aggregation: Q1 3.88, median 4.15, top 10 4.36–4.50; 13/64 below 3.81), and
     confirmed weak by ear.
  2. **Thin single-lens row.** English-only (`langs={"en"}`), one bundled house voice (`voice.wav`,
     7.84 s), and **no zero-shot cloning** — explicitly disclaimed in the card and paper §7 (short
     or phone-quality references were not good enough by ear, and level guidance overshoots on
     other voices, up to 8.0 fillers/100 words). Default lens only.
  3. **Mismatched to our prompts and single-take scoring.** The paper's headline 0.016–0.018 WER
     requires **best-of-5 Whisper reranking** (which also strips the fillers it is built for). On
     single takes at the released default (`level=1, g=3`), Table 5 reports **0.043–0.056 WER**,
     rising to **0.153 on numbers** and **0.24 on rare names** — directly hitting our technical /
     command prompts (`Parakeet TDT`, `LibriSpeech`, `Whisper Large V3`, `pytest ...`). Paper §7
     also reports **2/30 single takes looping to the frame limit**, and `clean_text()` drops
     apostrophes and rewrites `!` to `.`.
  4. **No speed or streaming hook.** ~2.9× RTFx (`RTF 0.35`) on an RTX PRO 6000 Blackwell; `say()`
     is non-streaming (first audio arrives only after full synthesis, so `ttfa_ms` equals
     `gen_s * 1000`), and the paper's ~100 ms first-audio latency is not exposed in the pip
     package.
  **Revisit if** Manifestro ships a checkpoint trained on genuinely wideband audio (useful content
  well above 8 kHz — e.g., native 24 kHz or 48 kHz recordings, with 48 kHz preferred) with improved
  by-ear quality, adds working zero-shot cloning, or the bench adds a conversational/dialogue
  prompt lens where spontaneous fillers are actually tested.

> **Surfaced 2026-12-07 (Tym asked: "is lure tts a new model to add to our bench?").** Triaged from
> HF metadata, the `Tesslate/Lure-TTS-0.6B` / `Tesslate/Lure-TTS-Turbo` cards, and the
> `smirki/lure-tts` and `smirki/lure-train` sources — nothing installed. Tym called skip.

- **[Lure TTS 0.6B & Lure TTS Turbo](https://huggingface.co/Tesslate/Lure-TTS-0.6B)** (Tesslate,
  [`Tesslate/Lure-TTS-0.6B`](https://huggingface.co/Tesslate/Lure-TTS-0.6B) and
  [`Tesslate/Lure-TTS-Turbo`](https://huggingface.co/Tesslate/Lure-TTS-Turbo); runtime
  [`smirki/lure-tts`](https://github.com/smirki/lure-tts), training
  [`smirki/lure-train`](https://github.com/smirki/lure-train); released 2026-10-24; Apache-2.0
  declared on cards and repos). **Skipped 2026-12-07 as a dormant research preview with thin scope.**
  `Lure-TTS-0.6B` is an SFT + voice-fidelity Dr.GRPO (step 150) post-training of
  `Qwen/Qwen3-TTS-12Hz-0.6B-Base` (24 kHz mono, 12.5 Hz 16-codebook codec); `Lure-TTS-Turbo` adds
  a 3-group V2s code-predictor head (`turbo_head.safetensors`, **112,239,872** params, replacing
  the 15 sequential code-predictor passes per frame with 3 grouped passes plus a small add-on MLP)
  and runs on-policy distillation (OPD) updating **both the talker (`model.safetensors`) and the
  grouped head** against frozen Lure. Card headlines "0.6B", while safetensors headers total
  **914,643,008** bf16 params in `model.safetensors` (matching `Qwen/Qwen3-TTS-12Hz-0.6B-Base`)
  plus **170,557,441** params in `speech_tokenizer/model.safetensors` (~1.085B full stack). Passes the protocol bar cleanly
  via single-process Python (`tts = Lure.load("/path/to/lure")`,
  `voice = tts.make_voice("ref.wav", "Transcript of ref.wav.", name="me")`,
  `tts.speak(text, voice, out="out.wav")` or streaming `tts.stream(text, voice)`). Base also loads
  in `qwen-tts`, while Turbo requires `lure-tts` (and `qwen-tts` disables `instruct` on 0.6B
  checkpoints).
  **Why skipped:**
  1. **Thin single-lens scope and 24 kHz output.** Pure zero-shot cloner (`NO_PRESET_VOICE` →
     Cloning lens only), **24 kHz** output (below our 48 kHz preference), and **English-only
     upstream-validated scope** (`langs={"en"}` for our bench: both checkpoints retain Qwen3-TTS's
     10 `codec_language_id` entries in `config.json` and accept those language names at runtime,
     but upstream only trains and validates English — *"Other languages have not been tested"*).
  2. **Main pitch is unmeasured here, and plain cloning SIM lags the field.** Its headline
     differentiator is 36 round-bracket inline tags (`(sigh)`, `(laugh)`, `(sharp inhale)`) plus
     optional free-text acting directions (`instruct`), which our plain canonical prompts do not
     exercise. While the card reports strong naturalness and intelligibility (LibriSpeech-PC UTMOS
     4.43 / Turbo 4.38; Seed-TTS WER 1.51 / Turbo 1.59), its own comparison table puts
     **Seed-TTS SIM at 0.653 (Turbo 0.654)** and **LibriSpeech-PC SIM at 0.638 (Turbo 0.641)** —
     below Qwen3-TTS (0.704), OmniVoice (0.729), CosyVoice3 (0.694 / 0.720), Ming 3.0 0.5B
     (0.691), IndexTTS2 (0.706), VoxCPM2 (0.753), dots.tts (0.770), and FireRedTTS3 (0.772).
  3. **Broken C++/CPU backend and untested Windows path.** The `lure-cuda` backend (forked from
     `faster-qwen3-tts` CUDA graphs; wheel-only deps, `transformers>=5.15.1,<6`,
     `qwen-tts-hf==0.1.1.post1`, no vLLM or flash-attn) is intact in the repo, but upstream
     explicitly marks Windows as untested. Meanwhile `backends/cpp` (the CPU/C++ path) cannot build
     from a public clone because `src/models/qwen3_tts/` (including lure-specific `turbo_head.cpp`
     and `prompt_segment.cpp`) was never committed (`smirki/lure-tts`
     [issue #2](https://github.com/smirki/lure-tts/issues/2), open since 2026-10-28), leaving Turbo
     CUDA-only on Windows and Linux.
  4. **Early, dormant research preview with open licensing hygiene.** Low traction as of 2026-12-07
     (309 downloads / 16 likes for `Lure-TTS-0.6B`, 175 / 6 for `Lure-TTS-Turbo`, 6 GitHub stars),
     no commits to `smirki/lure-tts` since 2026-10-25, cards warn *"Research preview. Weights,
     behaviour and this card can change between releases,"* and both
     [issue #2](https://github.com/smirki/lure-tts/issues/2) and
     [issue #3](https://github.com/smirki/lure-tts/issues/3) (open since 2026-11-08: no standalone
     `LICENSE` file in the HF weight repos and ambiguity around "research preview") remain
     unanswered.
  **Why it stays on the radar:** Our stock `qwentts_06b` row is held out in `publish.py` for decode
  runaways (only 1.7B `qwentts_fast` is live on Cloning), and pairing `lure` + `lure_turbo` on one
  engine would capture the **end-to-end release difference** between the two checkpoints (upstream
  reports L4 non-streaming `cuda` RTF 0.45 → 0.26 end to end, and 28.8 → 50.6 frames/s engine-only
  without codec decode when swapping the predictor on a fixed talker). Because `Lure.load()` loads
  each checkpoint's own talker weights and Turbo's OPD also updates the talker, timing the two
  releases does not isolate the 15-pass → 3-pass predictor speedup by itself — isolating the
  predictor requires holding the talker fixed (`turbo=0` vs `turbo=1` on one folder, as upstream
  did for its engine-only A/B).
  **Revisit if** (a) Tesslate ships a post-preview release with a `LICENSE` file in the weight
  repos and active maintenance; (b) `smirki/lure-tts` restores the missing `backends/cpp` sources
  or confirms Windows CUDA support and we want the `lure` + `lure_turbo` release pair (or a live
  0.6B Qwen3-TTS cloning row); or (c) the bench adds an expressive-tag / acting-direction lens that
  exercises its main differentiator.

> **Surfaced 2026-12-08 (Tym asked: "new tts? ... also grainspeech, mova-tts, holostts, OpenTTS-UK").** VoXtream3 was accepted (above); GrainSpeech was already logged as skipped on 2026-09-17 (unchanged); the remaining two models are skipped as Ukrainian-only and OpenTTS-UK is logged under Wrong modality below — triaged from HF/GitHub metadata and cards only, nothing installed.

- **[MOVA-TTS](https://huggingface.co/Mikhailo/mova-tts)** (`Mikhailo/mova-tts`, [`MykhailoMS/mova-tts`](https://github.com/MykhailoMS/mova-tts), 0.7B, Apache-2.0, 24 kHz, released 2026-11-21) — *skipped 2026-12-08, **Ukrainian-only**.* Full fine-tune of `neuphonic/neutts-air` (our `neutts_air`) on ~1,460 h of Ukrainian speech, running through `llama.cpp` GGUF (`Q8_0` / `Q4_K_M`) + gated `neuphonic/neucodec` (`pip install mova-tts`), with 4 bundled OpenTTS presets (`tetiana`, `mykyta`, `oleksa`, `lada`) and 3–12 s zero-shot cloning (Perth-watermarked). Fails before the inclusion bars: `harness.py:412–423` requires `"en"` in every model's `langs` (`BENCH_LANGS = {"en", "fr", "es"}`), and upstream explicitly states *"Ukrainian only. Latin words are transliterated by the front-end"* (`ipa-uk` + `naholos`, not eSpeak English). Same call as `FreyaTTS-small` and `Trendyol-TTS`. **Revisit only if** Ukrainian becomes a bench prompt language or an English-capable checkpoint ships.

- **[HolosTTS](https://huggingface.co/patriotyk/HolosTTS)** (`patriotyk/HolosTTS`, [`patriotyk/HolosTTS`](https://github.com/patriotyk/HolosTTS), MIT, 24 kHz, released 2026-07-27) — *skipped 2026-12-08, **Ukrainian-only**.* Streaming TTS with preset voices + 256-d `VoiceEncoder` cloning and multi-runtime packages (`holos-tts`, `holos-tts-onnx` FP32/INT8, `holos-tts-mlx`, `holos-tts-litert`; claims 3 ms first chunk on RTX 5090). Fails the same `harness.py` `"en"` requirement: takes Ukrainian IPA phonemes from `ukrainian-word-stress` + `ipa-uk` only (`language: uk`), with no English vocabulary or front end. (Also note the README discloses the bundled preset voices were taken without owner consent.) **Revisit only if** Ukrainian becomes a bench prompt language or an English-capable checkpoint ships.

## Runtime / tooling references (not bench models — watch list)

These aren't models to add; they're native **C++/ggml runtimes** (a "llama.cpp for audio") that reimplement several models we already track. Relevance to the bench is narrow and singular: a future **native-backend speed ceiling** for the Speed lens (the same weights running Nx faster than the Python reference path we currently time), and a possible way to cut per-model Python-env install pain. They do **not** add new models and do **not** change quality scores (same weights, no quant by default), so adopting one is a methodology call, not a new row. Both are also early/solo-maintained on a forked ggml. Revisit when streaming + a real server + stable CUDA land. Logged 2026-06-26 from an r/LocalLLaMA thread.

- **[audio.cpp](https://github.com/0xShug0/audio.cpp)** (0xShug0) — **TTS-first**. 12 of 25 model families released, overlapping our `pocket`, `chatterbox`, `omnivoice`, `voxcpm`, `qwentts`, `miotts`. Claims 3–5× vs the Python reference path on CUDA (no-quant fp16/fp32; warm-session RTFx up to ~48× real time on PocketTTS long-form). Caveats: no framework-wide streaming (offline only), self-described "naive" server, GGUF support pending, CPU barely optimized (author is CUDA-focused), and Windows French PocketTTS is broken (24-layer flow mismatch). Built clean-slate around a uniform module abstraction (every op, even ADD, is a metadata-carrying module) for a planned future feature.
- **[CrispASR](https://github.com/CrispStrobe/CrispASR)** (CrispStrobe, 349★) — **ASR-first** (Parakeet TDT, Canary 1B v2, Voxtral, Cohere Transcribe + universal forced alignment) but also does TTS (Qwen3-TTS, Orpheus, **IndexTTS**). **GGUF-native** and far more mature: WASM/iOS/Android/Flutter/Go/Python bindings, HF Space demo, Docker CUDA+Vulkan, AMD/HIP, ~71 runtimes. Overlaps our `indextts` (the by-ear cloning pick) + `qwentts`. The more deployment-ready of the two; the audio.cpp author started fresh rather than contribute here specifically to avoid retrofitting his module abstraction onto CrispASR's pragmatic structure.

> **Surfaced 2026-08-27 (Tym sent a Reddit link, "is this another model we skipped?").** It was not a
> skip — it was a model that did not exist at our last Audio8 triage. Added as `audio8_01b`.

- **[Audio8 TTS Preview 0.1B](https://huggingface.co/Audio8/Audio8-TTS-Preview-0.1b)** (Audio8,
  ~170M excluding the ~120M codec decoder, 44.1 kHz, 11 languages incl. French, zero-shot cloning
  **and** real `<|speaker:N|>` presets). **Added 2026-08-27.** The link came in via
  [r/LovingOpenSourceAI](https://www.reddit.com/r/LovingOpenSourceAI/comments/1vzw0hw/) pointing at
  the [ONNX INT8 build](https://huggingface.co/Audio8/audio8-TTS-0.1B-ONNX-INT8); the row we added is
  the **PyTorch base checkpoint behind it**. Timeline is why this was never triaged before: we added
  the 0.6B pair on 2026-08-04, the 0.1B base landed **2026-08-19**, the ONNX build **2026-08-25**.
  **It is not a shrunk 0.6B.** Its slow AR is a **Falcon-H1 hybrid (attention + Mamba)** where the
  0.6B's is plain attention, so `audio8` vs `audio8_01b` is a size+architecture pairing, distinct
  from the `audio8` vs `audio8_fast` engine pairing already on the board. Shares the venv and runner
  (`--variant base_01b`); Falcon-H1 ships inside the pinned transformers 4.57.5, so no extra install.
  **Smoke findings (Win-5090, 2026-08-27):** canonical prompt 3 completes at 16.95 s (~365 frames,
  well inside the 1024-frame cap); four speaker tags produce genuinely distinct voices (F0 144.6 /
  148.5 / 159.8 / 173.6 Hz, 29 Hz spread, differing spectral centroids) so it is
  `_PRESET_AND_CLONE`, **not** `NO_PRESET_VOICE`, and fills both lenses; generation is deterministic
  under a pinned seed; cloning tracks the reference (clone 132.4 Hz vs reference 137.8 Hz).
  **Two traps recorded in `docs/known-issues.md`:** (1) the licence **diverges from its 0.6B
  sibling** — the 0.6B is Apache-2.0, the 0.1B is the revenue-capped `Audio8 Community License
  v1.0`, so do not copy the sibling's registry row; (2) without `mamba-ssm` + `causal-conv1d`
  (no Windows wheels) transformers runs the naive Mamba path, making the 0.1B **slower than the
  3.5x larger 0.6B** on this rig — a floor, not the model's ceiling.
  **Note for the ONNX follow-up:** the ONNX repo self-tags `apache-2.0` while its declared
  `base_model` is the community-licensed 0.1B. That inconsistency is upstream's, and it should be
  resolved (or the stricter licence assumed) before an `audio8_01b_onnx` row is added. That row is
  otherwise attractive — it would be the board's only **torch-free CPU zero-shot cloner**, where
  every current CPU-only row (`kittentts`, `scyllasband`, `supertonic`, `piper`) is preset-only —
  but its inference code lives in the
  [GitHub repo](https://github.com/Audio8-AI/Audio8_TTS/tree/master/onnx_runtime), not the HF repo,
  so it needs its own venv and runner rather than a variant flag.

> **Surfaced 2026-09-15 (Tym sent two bare HF links, "how are these models for our bench?").**
> Both parents were **accepted** and are being added; what is recorded below is the *variant-level*
> scope decision, which is the part that would otherwise be re-litigated.

- **[FireRedTTS3-Instruct](https://huggingface.co/FireRedTeam/FireRedTTS3)** (FireRedTeam, 2.119B,
  the second checkpoint inside the same repo as the accepted `FireRedTTS3-Base`) — *skipped*. Its
  headline capability is **voice design**: describe a voice in natural language, get speech, no
  reference audio. That task shape was already deferred on this board when **MOSS-VoiceGenerator**
  was skipped ("orthogonal to either predefined or cloning TTS") — there is no lens for it. Its
  remaining path is zero-shot cloning, which duplicates the Base row it shares an architecture with
  (identical `dit_depth 11 / hidden 1024 / patch_size 4` config), so it would add a row without
  adding information. Skipping it also saves **8.5 GB** of download —
  `hf download --include 'fireredtts3_base/*' 'redae/*' 'campp/*' 'text_tokenizer/*'`.
  **Revisit if** a voice-design lens exists, or if a pinned instruction + seed is accepted as a
  legitimate "preset voice" — that would make it `_PRESET_AND_CLONE` and fill the default lens,
  where the Base row is cloning-only.

- **AuK Instruct-TTS** (the reference-free mode of the accepted [`tencent/AuK`](https://huggingface.co/tencent/AuK))
  — *skipped*, same reasoning: voice-design task shape, no lens, MOSS-VoiceGenerator precedent.
  Unlike FireRed's it is a *mode* of the same checkpoint rather than a separate one, so nothing is
  saved by skipping it; it simply is not benched. **Revisit** on the same condition.
  AuK's non-TTS tasks (speech enhancement, source separation, lyric and paralinguistic editing) are
  out of scope for a TTS bench and must not be counted toward its case — the Gepard rule about
  non-independent headline wins applies to non-independent *capabilities* too.

> **Surfaced 2026-09-17 (Tym sent an X link, "is this legit for our tts?").** The linked model is
> ASR, not TTS — logged under *Wrong modality* below. Its TTS sibling was triaged on its own merits
> and also skipped; that decision is here, because it is the one that would otherwise be
> re-litigated.

- **[Confucius4-TTS](https://huggingface.co/netease-youdao/Confucius4-TTS)** (NetEase Youdao,
  Apache-2.0 code *and* weights, 2.64 GB T2S + 417 MB S2A, 14 languages) — *skipped on value, not
  on quality or licence*. It clears three of the four bars cleanly, which is why the skip needs
  writing down: the LICENSE is stock Apache 2.0 (GitHub's `NOASSERTION` is its classifier tripping
  on the inserted copyright line — the HF `apache-2.0` tag is correct), the API is already our
  contract (`ConfuciusTTS(config, device).generate(text, lang, prompt_wav)` → tensor, plus
  `.sample_rate`), and the install is clone + `requirements.txt` with `torch`/`transformers`
  already pinned — **Amphion is training-only**, inference imports just the vendored
  `external/bigvgan` + `external/campplus`.
  **It fails the fourth bar — value the board doesn't already have.** Its headline is cross-lingual
  zero-shot cloning, and the board already carries **17 crosslingual cloners out of 74 models**
  (`MODEL_CROSSLINGUAL` in `report.py`), including `qwentts` and `omnivoice` — the two systems its
  own seed-tts-eval table shows beating or matching it. Against that, its **output is 22.05 kHz**
  (`config/inference_config.yaml`: `target_sample_rate: 22050`, BigVGAN 22khz — the model card
  never states this), which puts it in the `piper`/`luxtts` tier on a board that prefers 48 kHz.
  A row here would be comparable but not informative.
  Credit where due: the card is **honest** — its seed-tts-eval numbers are independent metrics
  (WER *and* SIM, not one metric counted four ways) and it openly shows Qwen3-TTS ahead on WER/CER
  and Seed-TTS ahead on SIM. It is not a gepard-style inflated case; it simply arrived late to a
  crowded lens.
  **Revisit if** (a) upstream ships a higher-SR vocoder — 22.05 kHz is the single strongest
  argument against it and it is a vocoder swap, not an architecture change; (b) a *non-English*
  quality gap opens on the board that its 14-language coverage would close, since fr/es are live
  bench prompts and its transcript-free cloning is genuinely rarer than its crosslinguality; or
  (c) a streaming/engine-pair lens makes `confuciustts/cli/inference_vllm.py` worth a `_fast` row.
  If it is ever added: **compute params from the safetensors, do not infer them from the 2.64 GB
  file size** (the NeuTTS Nano rule), verify the language list against `LANGUAGE_TOKEN_MAP` in
  `confuciustts/utils/text_utils.py` rather than the card, and note that `pytorch-lightning` in
  `requirements.txt` triggers the documented Windows cu128-torch-last downgrade trap.

> **Surfaced 2026-09-21 (Tym sent the GitHub link, "what about this one we need it?", then the
> arXiv link).** The paper confirms the README rather than changing it. Skipped — and the skip is
> a re-run of one already on this page, which is why it is worth the words.

- **[FreyaTTS-small](https://github.com/freyavoiceai/FreyaTTS)** (Freya Voice, 183.2M, Apache-2.0,
  48 kHz, [arXiv 2607.09530](https://arxiv.org/abs/2607.09530) v2) — *skipped 2026-09-21,
  **Turkish-only**.* Same call as [Trendyol-TTS](https://huggingface.co/Trendyol/Trendyol-TTS)
  (skipped 2026-06-09) and the same trap named in the VieNeu-TTS entry above.
  **It passes bars 1–4 cleanly** — clone + `pip install -r requirements.txt`, a clean
  `FreyaTTS.from_pretrained("freyavoice/freya-tts").synthesize(text)` → np.float32 @ 48 kHz API,
  genuinely real-time on a laptop CPU (RTF 0.70 fp32 on an M3, 0.10–0.11 on a 4090 in 1.5 GB), and
  Apache-2.0 weights *and* code. On every axis the bench measures except one, it is a good add.
  **It fails before the bars: the harness cannot represent it.** `harness.py:304–314` asserts every
  model's `langs` is a set containing `"en"` and drawn from `BENCH_LANGS = {en, fr, es}`. There is
  no legal entry for a Turkish model. That is not an oversight to patch — it is the bench's design,
  and this is the grep that should kill the next Turkish/Chinese/Vietnamese-only candidate in one
  step.
  **And it is Turkish all the way down, not Turkish-first-with-English-behind-it.** It is
  tokenizer-free over `freyatts/char_vocab.json` — 92 symbols of *Turkish orthography*, trained from
  scratch on Turkish speech with no phonemizer. Lowercase **`q` is not in the vocabulary at all**
  (uppercase `Q`/`W`/`X` and lowercase `w`/`x` are), so "quick" and "question" hit `<UNK>` before
  anything else goes wrong; and the rest of English would be read with Turkish letter-to-sound
  regardless. An English row here is WER ≈ 1.0 **for language reasons, not quality reasons** — the
  exact thing the Trendyol bullet was written to prevent. The paper's headline (beats XTTS-v2 and
  F5-TTS — both live rows here — at 40–55% of their params) is band-matched on its own
  **Freya-TR-Eval**; it says nothing about the board.
  **Even if Turkish were in scope it would be a thin row.** There is no speaker conditioning of any
  kind — no embedding, no speaker id, no reference prefix: the flow-matching noise `x0` *is* the
  voice, pinned to one canonical `LEYLA_SEED` (the card is honest that other seeds are "not Leyla
  at all"). So: **default lens only, no cloning row**, single voice. And its 48 kHz is not its own —
  AudioVAE2 is frozen and downloaded from [`openbmb/VoxCPM2`](https://huggingface.co/openbmb/VoxCPM2)
  at load time via the `voxcpm` package, and we already bench VoxCPM2. Both Turkish candidates to
  date ride VoxCPM2 components (Trendyol was a LoRA *on* it; Freya rents its VAE). Sizing up is not
  an option either: **FreyaTTS-large is explicitly not under the Apache licence** — commercial
  access by email only.
  **The English on the project page is subtitles, not samples** — checked 2026-09-21 after exactly
  that objection. Every clip on [freyatts.freyavoice.ai](https://freyatts.freyavoice.ai) is Turkish
  audio with an italic English *translation gloss* printed under it ("Kimlik doğrulaması için…" →
  "For identity verification, please key in your customer number and phone PIN"), across all five
  sections including the pretraining-progression table. The only other English on the site is the
  3D architecture walkthrough, offered "in English and Turkish" — that is UI copy, not synthesis.
  There is no English audio anywhere on the page.
  **Revisit only if Turkish becomes a bench prompt language** — i.e. a canonical `tr` prompt plus a
  `tr` path through `scoring/wer.py`, the same condition Trendyol was parked on. Note that
  condition is *not* met by fr (2026-06) and es (2026-09-15): those are en-anchored prompt
  languages, and `BENCH_LANGS` still requires `"en"`.
  If it is ever added: normalization spells digit runs out in Turkish and **numbers left as digits
  come out truncated** (the duration predictor sizes the utterance from the character sequence) —
  canonical prompt 3 would need watching.

> **Surfaced 2026-10-13 (Tym sent the HF link, "i cant run or add this right?").** Triaged from HF
> metadata and the card only — nothing downloaded.

- **[Fish Audio Drama 3](https://huggingface.co/fishaudio/drama-3)** (`fishaudio/drama-3`, created
  2026-10-01). **Skipped 2026-10-13 on hardware: it fits no rig.** 35.9B-param MoE (3B active),
  and the safetensors index puts that at 32.2B FP8-E4M3 expert params + 3.7B bf16 — **~40 GB of
  weights before KV cache or the codec**, against 32 GB on the 5090 and 24 GB on the 3090. The 3090
  is also Ampere, with no native FP8. The only documented inference path is an SGLang-Omni HTTP
  server (`sgl-omni serve`); the card's numbers are on H200s. License is the Fish Audio Research
  License, same family as `fish_s2`, so redistribution is not the blocker. Interesting on
  features (16 speaker tags, inline `[sighs]`/`[laughs]`, editing by continuation), which makes it
  the kind of model the board would want. **Revisit** if Fish ships a smaller/dense distill, a
  quantization that fits 32 GB with a single-process Python path, or a rig with ≥48 GB VRAM appears.
  - **Correction 2026-10-15: the hardware skip was wrong.** It assumed every weight had to sit in
    VRAM. With 3B active of 35.9B, the MoE experts can live in system RAM with a GPU expert
    cache. [ComfyUI-Drama3](https://github.com/PedroMarinhoDev/ComfyUI-Drama3) (2026-10-14,
    GPL-3 code) does this: about 12 GB of VRAM peak and ~48 GB of system RAM for the original FP8
    file, measured by the author on a 3090. Both rigs clear that (5090 box 128 GB, Linux 3090
    64 GB). Its `drama3/` package (`load_drama3`, `load_codec`, `generate`) can be driven
    in-process with ComfyUI v0.40 imported as a library, so the single-process bar is met.
    **Reopened, then SHIPPED 2026-10-15 as `drama3`** (cloning board; see docs/known-issues.md). Caveats: a third-party port that nobody has checked against
    Fish's output (A/B it against the hosted API), and its speed is the port's offload engine
    (~46 ms per frame = real time, bound by single-core CPU speed), not the model's.
    **Re-benched 2026-10-29** on Fish's silent weight re-upload (`78e5ab7`, 909/912 tensors
    changed), which now matches the hosted app's pacing; see known-issues. Same day: port bumped
    to 8cb3c64 (CUDA-graph decode, 2–3.5× faster; needs the DynamicVRAM init in the runner).

> **Surfaced 2026-12-23 (Tym sent the HF link, "new model? go bench").**

- **[ZONOS3-Small](https://huggingface.co/Zyphra/ZONOS3-Small)** (Zyphra, Apache-2.0, HF repo created
  2026-12-17, announced 2026-12-22). **Added as `zonos3_small`** (cloning board). 61B MoE, 3.9B active, 44.1 kHz.
  On paper it fits no rig: the vendor engine is Hopper-only (`sm_90a`) and wants ~40 GiB of VRAM at NVFP4,
  ~73 at q8. The `drama3` lesson applies: experts go in system RAM behind a GPU cache. No port existed on
  day one (audio.cpp had only the Mini loader, though Zyphra already ships audio.cpp GGUFs; MLX is Mac-only),
  so the row runs stock Transformers with one module replaced (`runners/_zonos3_small_experts.py`) and
  Zyphra's own NVFP4 expert file. **Its speed is that offload path, not the model's.** ZONOS3-Mini stays a
  separate row: different checkpoint, different size class. **Revisit the engine** when audio.cpp (or another
  runtime) loads the Small GGUFs with CPU-resident experts; it should be faster than this path.

## Wrong modality (not a bench row at any size)

- **[Confucius4-R2T2](https://github.com/netease-youdao/Confucius4-R2T2)** (NetEase Youdao, 2B,
  built on Qwen3-ASR) — *skipped, 2026-09-17*. Circulated as "this new 2B open-source speech model"
  and easy to mistake for TTS; it is **streaming ASR** (speech → text), an append-only transcriber
  with a ~200 ms commit latency. There is no synthesis path, so there is no row to add. Recorded
  only so the same link is not re-triaged. **Revisit never** as a bench row — but note it is a
  live candidate for the *scoring* side (`scoring/wer.py` runs an ASR model) and for Cicero's
  listen path, which are separate decisions. Its sibling **Confucius4-TTS** is a genuine TTS
  candidate and is triaged on its own merits, not this one's.

- **[Samsone](https://github.com/SamsungLabs/samsone)** (Samsung Labs, 99M / 134M / 356M,
  Interspeech 2026) — *skipped, 2026-09-21*, surfaced as a bare GitHub link, "does this fit within
  our stack?". It is a family of **Small Audio Language Models** for audio *understanding*:
  `Samsone134M()(audio="x.wav", prompt="Caption the audio")` → a **string**. Audio in, text out —
  the inverse of this bench. There is no synthesis path anywhere in it: a recursive tree of `main`
  matches nothing for `tts|vocod|synth|decoder|codec|speech`, and `src/samsone/` is
  data / evaluation (MMAU, MMAU-Pro) / experiments / inference around an audio feature extractor
  bolted to a text backbone (`prompt_templates/` names SmolLM2-135M/360M and Qwen3-0.6B). The
  v1.0.0 release ships `Samsone{99,134,356}M_{audio,text}_model.pte` + `*_bf16.ckpt` — encoder and
  LM, no vocoder. So there is no row to add at any size, and the on-device angle (ExecuTorch,
  Android app) does not change that.
  **It also has no licence.** No `LICENSE` file in the repo tree, no `license` field in
  `pyproject.toml`, and nothing licence-shaped among the release assets — "Open" appears only in
  the title. That alone would fail the redistribution bar even if it *were* TTS, since the bench
  publishes generated wavs.
  **Revisit never** as a bench row. Unlike Confucius4-R2T2 above it is **not** a drop-in
  scoring-layer candidate either: `scoring/wer.py` needs a transcriber and NAQ would need a
  quality predictor, whereas this is a multiple-choice audio *reasoner* whose own weakest MMAU
  subset is speech (MMAU-Speech 38–48% vs 71–76% on sound) — and UTMOS already beat our NAQ proxy 62.5% vs
  39% on Tym's ground truth, so a 134M captioner is not the thing that closes that gap. Revisit
  only if a licence lands **and** a concrete speech-judging task exists for it, not on the licence
  alone.
  If anyone ever does install it: `requires-python >= 3.12`, `torch==2.9.1` and
  `executorch==1.0.1` both hard-pinned (ExecuTorch Windows wheels are doubtful), and the deps carry
  **both** `lightning` *and* `clearml` — the two documented Windows cu128-torch-last downgrade
  traps in a single file. Checkpoints come from the GitHub Release into `~/.cache/samsone`, not HF,
  so the `refs/main` SHA trick for detecting moved weights does not apply.

- **[OpenTTS-UK](https://huggingface.co/datasets/Yehor/opentts-uk)** (`Yehor/opentts-uk`, [`egorsmkv/opentts-paper`](https://github.com/egorsmkv/opentts-paper), published 2026-12-07) — *skipped 2026-12-08, **not a model (corpus + benchmark paper)**.* Cleaned and stress-annotated 24.45 h / 48 kHz multi-speaker Ukrainian TTS dataset (23,738 utterances across 5 speakers: `kateryna`, `lada`, `tetiana`, `mykyta`, `oleksa`; Apache-2.0 for four, CC-BY-NC for `kateryna`) plus evaluation scripts/tables of existing Ukrainian and cloning models. There is no TTS checkpoint or inference package to bench. **Revisit never** as a bench row.
