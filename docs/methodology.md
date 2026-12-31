# Methodology

## Why these axes

Open TTS models advertise speed numbers from cherry-picked hardware, often confusing cold and warm starts, and never tell you what the output sounds like. tts-bench measures, on whatever hardware you point it at:

- **Speed** — cold + warm TTFA, RTFx, peak RAM, peak VRAM. Cold = first run after process start. Warm = subsequent runs.
- **Samples** — every model × prompt rendered with an inline audio player so you can pick by ear. Sourced from a single rig per model (see "Speed is per-rig; samples are single-source" below), not duplicated across rigs.
- **Voice cloning** — same prompts, same reference voice, ranked subjectively. See [cloning.md](cloning.md).

`scoring/wer.py` knows only en/fr/es; any other language is transcribed as English. To score Japanese, use kana CER: convert both transcripts with `pyopenjtalk.g2p(kana=True)` before comparing, since WER needs word boundaries.

**A new Scores column has to beat UTMOS at predicting held-out arena votes**, with models held out of training. Agreement on the votes it was fit to doesn't count. That's why there is no prosody column: when the F0 features were tested against the arena votes on 2026-11-10, none of them cleared that bar. With this few prompts, UTMOS and SIM rank models usefully, but WER only flags failures (truncation, runaways, wrong language). It can't rank the clean models; a rough estimate is that separating a 0.04 WER gap would take about 40 prompts.

## NAQ

NAQ estimates how human a voice's delivery sounds on a 0–100 scale. Higher scores indicate more natural speech. The scale uses 90 as a reference for ordinary human speech. The [earlier scores](https://github.com/5uck1ess/tts-bench/blob/82ba2a8d722b7d19b0d9851476edf36be36269ee/scoring/naq_scores.csv) estimated the probability of listener preference. Compare scores only within the same version.

We fixed the predictions before evaluating [VOX-DUB](https://huggingface.co/datasets/toloka/VOX-DUB), where listeners rated naturalness and sound quality separately. We compared four systems dubbing 76 videos into English. On 1,793 naturalness judgments with a clear choice, NAQ agreed with listeners **65.9%** of the time, compared with **60.9%** for a reconstruction of the earlier scorer. Resampling whole videos gave a 95% confidence interval of +2.8 to +7.1 percentage points for the gain.

The scorer still confuses naturalness with recording quality. In the 454 cases where a listener preferred one clip for naturalness and the other for sound quality, NAQ matched the naturalness choice only 33% of the time. Whispers and unusually slow speech can also score low. When scores are close, [listen to several prompts](https://5uck1ess.github.io/tts-bench/listen.html) before choosing.

The [five-take results](../scoring/naq_takes.csv) cover four English prompts per default voice. We average the five scores for each prompt, then give each prompt equal weight. Only voices with all 20 scores qualify for the NAQ ranking. The Scores page shows incomplete coverage. For example, sanoTTS Heart-Nano scored 15/20 because prompt 3 exceeded its input limit. The Pareto chart also requires a word error rate.

We generated five local takes and added two hosted takes to the original three using the same voice and settings. Hosted services can change between runs. Some engines return identical audio on repeated requests. Each request counts once, and the **distinct** column counts unique decoded recordings within each prompt. Repeated audio provides less evidence about variability.

The player offers a sample. WER, UTMOS and health checks still use the original benchmark recordings. The [original clip scores](../scoring/naq_scores.csv) remain available for comparison. The NAQ formula is unchanged.

## Pocket-TTS version labels

Record the release used for each artifact in the run's `meta.json`. For example, a Linux timing refresh that retained earlier WAVs has this entry.

```json
{
  "model_versions": {
    "pocket": {"speed": "4.0.0", "audio": "3.1.0"}
  }
}
```

Update the corresponding field whenever replacing timings or clips. Keep the other field if those artifacts are unchanged. Speed tables, charts and winners read `speed`. Samples, Listen and Scores read `audio` from the selected source. Use `null` for an explicitly unknown version.

For historical runs without a field, `report.py` matches the canonical directory and the corresponding Pocket data at Pages commit `aa7ec98`. Speed uses a fingerprint of the parsed Pocket measurements. Audio uses a separate fingerprint of the Pocket WAV filenames and bytes. An unrecognized artifact displays simply as **Pocket-TTS**. The installed package and the directory's capture date cannot identify a model within a merged run.

## Speed is per-rig; samples are single-source

Speed and samples depend on the hardware very differently, so they're collected and published differently:

- **Speed (TTFA, RTFx, peak RAM/VRAM) is genuinely hardware-dependent.** A 5090, a 3090, and an M4 give different numbers, and that difference is the whole point. So the full bench runs on **every rig**, and the leaderboard shows all of them side by side.
- **Samples (the audio itself) are essentially hardware-independent.** The same model, prompt, and voice produce acoustically the same clip regardless of which GPU runs it — the output is a function of weights + inference code, not the device. The *only* cross-rig difference is **quantization/precision** (fp16 vs Q8 vs MLX-4bit), and even that is only sometimes audible. Publishing the same clip once per rig is therefore just duplication that makes the samples page harder to navigate, not richer.

So we publish **one sample per (model, voice mode)** — default voice and cloning are different voices, so a cloneable model has up to two — chosen by a single sourcing rule:

> **Windows-first, then Linux, then Mac.** Use the Windows-5090 (fp16) clip for every model Windows can run; fall back to Linux-3090, then Mac (Apple-Silicon/MLX), only for models Windows **can't** run.

Windows-first is, in practice, *highest-fidelity-first* — the 5090 runs most models at full precision. The only models that fall through to another rig are the ones Windows genuinely can't run:

- **Voxtral** → Mac (MLX-4bit; Windows has no vLLM wheel).
- **fish_s2 / metavoice / step_editx** → Linux (Linux-only runners).

Two rules keep the single source honest:

1. **"Can run it" means "can produce audio at all" — speed is irrelevant for sample sourcing.** A model that's slow on Windows is still a valid Windows sample; we're choosing an already-generated clip, not re-running anything for the sake of samples.
2. **Cloning samples must use the same reference voice across rigs** (`reference/chris_hemsworth_15s.wav`) so the fallback clips stay comparable to the Windows ones.

This is why a full re-bench on each rig is still expected for **speed**, while **samples** never need to be re-run anywhere they already exist on a higher-priority rig.

## Why cold vs warm

Cold TTFA is what an always-on agent experiences on its first request after a deploy or restart. Warm TTFA is what every subsequent request experiences. Vendor numbers usually quote warm — that's not what users feel during cold start.

## Why reproducible

Every install is `uv` + Python 3.11 + a per-model venv. From a clean machine to a populated `results/` directory is under 15 minutes. The bench has already disproved one vendor claim — NeuTTS Air's "2× realtime on AMD Ryzen 9" turned into 0.9× RTFx on x86 Windows CPU.

## What gets reported

Every per-rig run produces a results directory with `results.csv`, `meta.json`, the generated wavs, and three HTML pages: a landing card (`index.html`), a speed view (`speed.html`), and a by-prompt audio gallery (`samples.html`). The gh-pages site mirrors these so you can compare without running anything locally.

## The homepage chart

The chart plots the Default voice averages from the Scores page: NAQ against word error rate, local models and hosted APIs together. A model is on the Pareto frontier when no other model shown is at least as good on both and better on one. Switching to Local or Hosted recomputes the frontier. A model missing either score is not plotted and is named under "How to read this chart".

The default view covers the high-quality region (`pareto.FOCUS`) and says how many models it leaves out. Nearby frontier positions are not significant: as noted above, this prompt set cannot rank clean models by WER.

To rebuild the site pages into an existing copy of the gh-pages tree, without git: `python publish.py --rebuild-pages --pages-dir <dir>`.
