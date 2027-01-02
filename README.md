<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-flat-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/logo-flat-light.svg">
    <img alt="tts-bench" src="assets/logo-flat-dark.svg" width="360">
  </picture>
</p>

**[111 local models](docs/models.md) · [34 hosted APIs](https://5uck1ess.github.io/tts-bench/hosted.html) · [71 local models support voice cloning](docs/cloning.md)**

## TL;DR

**101 default voices compared** across 67 local models and 34 hosted APIs. Each naturalness score averages [five takes on each of four English prompts](scoring/naq_takes.csv). Higher means more natural-sounding delivery. Farther left means fewer word errors. Pick a point on the interactive chart to hear the voice.

[![Default voices in the upper-left region of the benchmark. Blue circles are local models and amber diamonds are hosted APIs. The dashed line connects the best trade-offs between naturalness and word error rate.](assets/pareto-preview.png)](https://5uck1ess.github.io/tts-bench/)

[Explore the interactive chart →](https://5uck1ess.github.io/tts-bench/) · The dashed line connects models with the best trade-offs between naturalness and accuracy.

## Explore the benchmark

| | |
|---|---|
| **[Listen](https://5uck1ess.github.io/tts-bench/listen.html)** | Compare local models and hosted APIs on the same prompts, including voice cloning |
| **[Scores](https://5uck1ess.github.io/tts-bench/scores.html)** | Naturalness, word errors and cloning similarity |
| **[Speed](https://5uck1ess.github.io/tts-bench/speed.html)** | Time to first audio, realtime factor and memory, per machine |
| **[Hosted APIs](https://5uck1ess.github.io/tts-bench/hosted.html)** | API latency, pricing and cloning details |
| **[Capabilities](https://5uck1ess.github.io/tts-bench/capabilities.html)** | Languages, licenses, cloning, CPU support, with filters |
| **[Vote](https://5uck1ess-tts-arena.hf.space)** | Pick the better of two unnamed clips. No login, about 5 seconds a vote |

## What the numbers mean

| Metric | Meaning | Better |
|---|---|---|
| **NAQ** | How human the delivery sounds, estimated on a 0–100 scale for default voices | Higher |
| **WER** | Word error rate: how much of the text a speech recognizer gets wrong. It catches failures; small gaps are noise | Lower |
| **UTMOS** | Predicted naturalness, mostly how clean the audio is | Higher |
| **SIM** | How closely a clone matches the reference voice | Higher |
| **TTFA** | Time to first audio, cold (first run) and warm | Lower |
| **RTFx** | Speed against realtime: 2× makes two seconds of audio per second | Higher |

NAQ is a prediction. A few points can depend on the prompt, so [listen side by side](https://5uck1ess.github.io/tts-bench/listen.html) before choosing. See [how we checked NAQ](docs/methodology.md#naq) or [vote in the blind arena](https://5uck1ess-tts-arena.hf.space).

## Quick start

You need [`uv`](https://github.com/astral-sh/uv) and Python 3.11. Start with a few models:

```powershell
# Windows
.\install.ps1 kokoro,piper,miso
python bench.py
```

```bash
# macOS / Linux
./install.sh kokoro piper miso
python bench.py
```

| Command | What it does |
|---|---|
| `python bench.py` | Benchmark every installed model and write a report |
| `python compare.py "your phrase"` | Hear one phrase from each model |
| `python speak.py kokoro` | Type and listen to one model |
| `python bench.py --reference reference/myvoice.wav` | Benchmark cloning with your own voice clip ([formats](docs/cloning.md)) |

<details>
<summary>Full install, disk space and model names</summary>

Run `.\install.ps1` or `./install.sh` with no names to install everything. It takes about 10–15 minutes. Disk for the full set is large: **~39 GB of per-model venvs** in the repo, plus **~125 GB of model weights** downloaded to your Hugging Face cache (`~/.cache/huggingface`, **not** the repo) — **~165 GB all-in**. Individual models are far smaller, so installing a subset costs a fraction of that.

Pass model names to install only those (names = the `venvs/<name>` slugs, which match the models in [docs/models.md](docs/models.md) — lowercase, e.g. `kokoro`, `f5tts`, `chatterbox`, `miso`). A few share one install: `kokoro` covers Kokoro + Kokoro-Turbo, `pocket` covers Pocket-TTS v4 + Pocket-TTS 18M, `neutts` covers NeuTTS Air + Nano, `chatterbox` both ChatterBox variants, `vibevoice` the 0.5B/1.5B, `moss_tts` both MOSS checkpoints, `inflect` both Inflect v2 sizes, `hojo` both Hojo-TTS-Light sizes, `qwentts` the 1.7B Base + both 0.6B checkpoints, `fish` is Fish Speech 1.5. Add `scoring` (plus `scoring_sim` on Linux) for the objective-metrics venv. `bench.py` only runs models whose venv exists, so a partial install benches cleanly — install more models later by re-running with new names.

</details>

## Models

[docs/models.md](docs/models.md) lists every local model with its size, languages, sample rate, voice controls and license. Hosted APIs are in [docs/hosted.md](docs/hosted.md).

To add a model, see [docs/architecture.md](docs/architecture.md).

## Test hardware

| Machine | Used for |
|---|---|
| Windows desktop (Ryzen 9 9950X3D / 128 GB / RTX 5090 32 GB) | Windows CPU + CUDA bench rows |
| Linux workstation (Ryzen 9 5900XT / 64 GB / RTX 3090 24 GB, Ubuntu Server 24.04) | Linux CPU + CUDA; the only rig that runs Fish-Speech S2 natively |
| Mac (Apple M4 / 16 GB / M4 GPU) | Mac CPU + MPS bench rows |

If you reproduce on different hardware, file an issue or PR with your results and we'll add a column.

## Docs

- **Results:** [benchmark tables](docs/results.md) · [cloning ranking](docs/cloning.md) · [Spanish long-form](docs/spanish-longform.md) · [prosody report](docs/prosody-report.md)
- **Models:** [full list](docs/models.md) · [expressive control](docs/expressive-control.md) · [known issues and licenses](docs/known-issues.md) · [considered but skipped](docs/considered.md)
- **How it works:** [methodology](docs/methodology.md) · [architecture](docs/architecture.md) · [hosted APIs](docs/hosted.md) · [open tasks](docs/tasks.md)

## License

MIT for the bench code in this repo. **Each TTS model has its own license** — see [docs/known-issues.md](docs/known-issues.md) for the full per-model table.

## Support

If this bench saved you a weekend of writing your own:

<a href="https://ko-fi.com/5uck1ess" target="_blank"><img src="https://storage.ko-fi.com/cdn/kofi2.png?v=3" alt="Buy me a coffee at ko-fi.com" height="50" /></a>
