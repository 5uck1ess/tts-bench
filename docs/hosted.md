# Hosted (paid API) models — design

Status: DRAFT 2026-10-28. Origin: [issue #14](https://github.com/5uck1ess/tts-bench/issues/14) (Giggy asked
whether hosted-only models can enter the gallery and arena).

## The board today (December 2026)

**[5uck1ess.github.io/tts-bench/hosted.html](https://5uck1ess.github.io/tts-bench/hosted.html)** has a separate board for **34 paid cloud TTS APIs**. Their speed is never ranked against the local models: a hosted call includes the network and the vendor's queue, and you can't run it on your own hardware. Quality is a different matter: the same prompts and scorers apply, so the Scores page's Default voice view can show hosted APIs beside the local models (Local / Hosted / Both). Cloning stays separate, because the hosted vendors clone a different reference voice.

**Measured the same way for every vendor.** Each vendor reads the bench prompts (English, French and Spanish) with its documented default voice.
- **Speed:** time to first speech (first sample above −40 dBFS), measured from the US East Coast. The board shows warm-connection numbers, sampled over several days. HTTP and WebSocket are compared for vendors that offer both.
- **Quality:** UTMOS, WER and Health, scored with the same pipeline as the local Scores lens.
- **Price:** dollars per 1M characters, read from each vendor's pricing page.
- [Listen](https://5uck1ess.github.io/tts-bench/listen.html#hosted) has all published takes and the cloning reference. The model names on Hosted APIs link directly to their recordings.

**Cloning lens.** **25 of the 34 can clone over their API or console.** Each clones the same consented reference voice, published as "Reference voice". Each vendor gets the longest sample it accepts, so a product that needs more audio isn't penalised. The page shows each vendor's documented minimum and recommended length, and SIM scores the clone against the reference. The other 9 are listed with the reason they can't clone on our route: enterprise-only, sales-gated, dashboard-only, or none.

**Vendors:** ElevenLabs (v4, v4 Turbo) · Cartesia Sonic 3.6 · Gemini 3.8 Flash TTS · Inworld TTS-2 · Speechify SIMBA 3.5 · Fish Audio (S3 Pro, Drama 3) · Boson AI Higgs TTS 3.1 · Spero TTS · Neuphonic NeuTTS-Max · Mistral Voxtral TTS 3 · xAI TTS · Rime Coda · AssemblyAI TTS-1 · Soniox TTS v2 · Giggy TTS · StepFun Step-Audio 3 · Smallest.ai Lightning v3.1 Pro · Deepgram Flux · Microsoft MAI-Voice-2.1 · MiniMax speech-2.8-hd (via OpenRouter) · VUI Labs Luna · OpenAI (gpt-4o-mini-tts, gpt-realtime-2.1) · Murf Falcon 2.1 · HeyGen Voice 1 · Bland Speech v3 · Gradium · Async Flash v1.5 · Palabra TTS · Resemble Ultra · Voicefinder Voyager 1 · Phonic Merritt.

Collector and adapters: `scripts/hosted/`. Running it needs your own API keys and spends real money (a full sweep costs a few dollars). Some vendors' terms restrict benchmarking; a vendor that objects is removed.

## Rule: separate everything

Hosted models never touch the local board. Separate clip tree, results CSV, speed table, Scores table,
page tab and arena pool with its own Elo. No hosted row is ranked against a local row anywhere, and no
merged "overall" ranking exists. The local board stays a measure of *models on known hardware*; the
hosted board is a measure of *products as a buyer gets them*.

**Exceptions, default voice only:** the Scores page can show hosted and local rows together (2026-11-02), and
the homepage chart plots both on naturalness and word error rate (2026-12-29). Speed and cloning stay separate.

## Roster (v1)

**Locked 2026-10-29 (latest + best per vendor, 24 models):**

1. ElevenLabs Eleven v4
2. ElevenLabs Eleven v4 Turbo
3. HeyGen Voice
4. Qwen-Audio-3.1-TTS-Plus
5. Cartesia Sonic 3.6
6. Gemini 3.8 Flash TTS
7. Inworld Realtime TTS-2 (Tym: released 2026-10-29; confirm the API model id at adapter time)
8. Speechify SIMBA 3.5 (replaces 3.2: newer, adds fr/es)
9. Fish Audio Drama 3
10. Mistral Voxtral 3 TTS
11. xAI TTS
12. Rime Coda (replaces Arcana, no longer on Rime's pricing page; 8 langs, $50/1M)
13. AssemblyAI TTS-1
14. Soniox TTS v2
15. Giggy TTS
16. StepFun stepaudio-3-tts (replaces StepAudio 2.5; $36/1M nominal)
17. Smallest.ai Lightning v3.1 Pro
18. Deepgram Flux TTS (~$45/1M third-party, English only)
19. Microsoft MAI-Voice-2.1 ($22/1M, 23 langs)
20. MiniMax speech-2.8-hd ($100/1M) — **via OpenRouter** (`minimax/speech-2.8-hd`) to avoid MiniMax's $25
    minimum top-up. Default voice only (OpenRouter's speech endpoint has no cloning); the row and its speed
    numbers are labelled "via OpenRouter" (extra relay hop)
21. VUI Labs Luna ($15/1M; AA #7 on 2026-09-25)
22. OpenAI gpt-4o-mini-tts (retires 2027-01-06; check for a successor at adapter time)
23. Murf Falcon 2 ($10/1M)

Added 2026-11-02 after a gap check against the Artificial Analysis provider board:
- **Palabra TTS** (WebSocket only, API instant clone). It isn't on Artificial Analysis; it showed up
  in the church-translation research instead.
- **Resemble Ultra** (HTTP stream; clone made in the console). Resemble's site now leads with
  deepfake detection, but Ultra is its live TTS; every Chatterbox-era hosted model is end-of-life.

Added 2026-11-18 (Tym): **Voicefinder Voyager 1** (`voyager-1`, HTTP, API instant clone from a
<=14 s recording). Synchronous only: its `/stream` route sends nothing until the whole file is
generated and signed, so the row has no first-speech time. Every file carries a watermark and a
trailing C2PA chunk, which the collector keeps byte-for-byte (`Adapter.keep_bytes`).

Added 2026-11-23 (Tym): **Phonic Merritt** (`merritt`, HTTP). Phonic's product is speech-to-speech
agents (Phonic-1.1 released the same day), which answer rather than read and so can't take the bench
prompts. Its documented TTS is the voice "Preview" endpoint (`POST /v1/tts`): synchronous, base64
PCM16 at 44.1 kHz, so no first-speech time. Not priced on its own (Phonic bills conversation
minutes). No self-serve cloning: custom voices are provisioned by Phonic.

Added 2026-12-02 (Tym): **Fish Audio S3 Pro** (`s3-pro`, HTTP streaming). Same `POST /v1/tts`
route, PCM16 at 44.1 kHz, `latency: "balanced"` (API default), and pinned voice Adrian
(`bf322df2096a46f18c579d0baa36f41d`) as Fish Drama 3. 68 languages (`en`, `fr`, `es` are Tier 1
Native); API cloning reuses the 24.8 s cut (`POST /model` voice IDs work across backends). Billed
at $15/1M UTF-8 bytes on `s3-pro` (`s3-pro-free` is $0 under fair-use limits without
`latency: "low"`, so the board benchmarks paid `s3-pro`). Fish ToS read 2026-11-01.

Added 2026-12-03 (Tym): **Boson AI Higgs TTS 3.1** (`higgs-tts-3.1`, HTTP streaming). `POST /v1/audio/speech` with `stream: true`, `response_format: "pcm"` (raw PCM16 at 24 kHz, unpaced), pinned default voice `louise` (explicit OpenAPI default), and ISO 639-3 `language` (`eng` / `fra` / `spa`). 197 languages documented (101 benchmarked at WER/CER < 5, including `en`, `fr`, `es`). WebSocket twin (`wss://api.boson.ai/v1/audio/speech/live`) is sampled alongside HTTP (close on first speech, paced at playback speed, so the board keeps HTTP). API cloning uses `POST /v1/audio/voices` with the 24.8 s cut and `ref_text` (3 s min, 5–30 s recommended; audio over 30 s is trimmed and its transcript ignored). Priced at $14/1M chars ($0.014/1k chars; generated audio free).

Added 2026-12-04 (Tym): **Spero TTS** (`spero-v1`, HTTP streaming). `POST /v1/audio/speech` with `stream: true`, `response_format: "pcm"` (raw PCM16 at 24 kHz, `Content-Type: audio/pcm;rate=24000;channels=1`), and pinned default voice `spero-f1` (the documented quickstart voice and the only voice supporting `stream: true`; `spero-m1` is file-only and returns HTTP 400 on streaming). English (`en-US`) only; streaming requests are limited to 1 paragraph / 600 chars and cannot combine with `speed` or `sample_rate`. No voice cloning (catalog voices only). Priced at $20/1M input chars prepaid ($2 free signup credit; Free Launch Week $0 promo 2026-12-04–11 has ended).

Added 2026-12-29 (Tym): **Neuphonic NeuTTS-Max** (`neutts_max`, WebSocket). `wss://api.neuphonic.com/speak/{lang}` with PCM16 at 24 kHz; the HTTP twin is `POST /sse/speak/{lang}`. In a 10-call warm A/B (2026-12-29) the socket reached first speech in 73 ms median against 229 ms over HTTP, so the board runs the socket. Each utterance is preceded by `<RESET>`, because a warm socket otherwise carries the previous utterance's prosody over. 44 languages, but a voice speaks only its own language, so each language uses the voice `GET /voices` flags as default: Paul (en, also the quickstart voice), Camille (fr), Alois (es, Peruvian). The API has no model parameter; the docs say every cloud voice runs on NeuTTS-Max. API cloning (`POST /voices`, over 3 s and at most 10 s) returns HTTP 403 on the free plan ("not available in your subscription tier"); it needs a paid plan (from Onigiri, $5/month). Clones made 2026-12-29 from the 9.8 s cut, one voice per language: English and Spanish. French is not run, because the API refuses the English recording for a French voice (HTTP 400, "no transcript was produced for this recording").

Waiting: Qwen-Audio-3.1-TTS-Plus — previously held on Alibaba's ID-verified Model Studio; as of 2026-12-02 it is available on OpenRouter (`qwen/qwen-audio-3.1-tts-plus`, alongside `qwen/qwen-audio-3.1-tts-next`), unblocking a default-voice-only OpenRouter row (same route as MiniMax).

Dropped: Gemini Flash-Lite (cheap tier of the same vendor); Hume Octave 2 (Hume is shutting down its
TTS voices, per Tym 2026-10-29).

Account funding (Tym, 2026-10-29): HeyGen $5 minimum, Mistral $10 minimum, StepFun $10 (loaded),
xAI $20 left, ElevenLabs on existing credits; the rest have free credit. Sources: homebase
`wiki/research/deepfake/voice/tts-refresh-sep2026.md`, `wiki/research/pipecat-service-catalog-oct2026.md`.
The table below predates the lock and still has older per-row notes.

Prices are list $/1M chars, taken from homebase research (initial read dates 2026-09-25 → 2026-10-28, re-checked against live vendor pages and `homebase/wiki/setup/artifact-refresh.md` on 2026-12-26): `wiki/research/deepfake/voice/tts-refresh-sep2026.md`
(TR), `wiki/research/pipecat-service-catalog-oct2026.md` (PC), `wiki/research/phone-voice-agent-cost-sep2026.md`
(PV), `wiki/setup/artifact-refresh.md` (AR). Per-minute/token prices are converted at ~900 chars per
minute of speech and marked ≈. Re-check each against the vendor page on publish day.

| Model | $/1M chars | As published | Source | Notes |
|---|---|---|---|---|
| Eleven v4 | $80 | $0.08/1k | TR | launch promo ended Oct 12 |
| Eleven v4 Turbo | $40 | $0.04/1k | TR | |
| Rime Coda | $50 | $0.05/min Flex ($0.04 Scale) | rime.ai/pricing (12-26) | marketed as Coda v2 (modelId stays "coda") |
| Giggy (streaming) | $10 | $10/1M | TR, AR (12-07) | Pro pack or larger; non-streaming Fast $0.80, Batch $0.60 |
| Cartesia Sonic 3.6 | $38–65 | credits = chars, by plan | TR | $65 Pro · $45 Startup · $38 Scale |
| Gemini 3.8 Flash TTS | ≈$15 | $0.50/1M text in + $9/1M audio out | TR | ≈$0.0135/min; doubles 2027-01-01 |
| Inworld TTS-2 | $20 | $20/1M on-demand | inworld.ai/pricing (12-26) | dropped from $25; → $5 enterprise |
| Speechify SIMBA 3.5 | $10–15 | $15/$12/$10 per 1M by plan | speechify.ai/pricing (12-26) | Starter/Pro/Scale; half-price launch ended 2026-11-21 |
| Fish Drama 3 | $50 | $50/1M UTF-8 bytes | AR (12-21) | $10 launch promo ended 2026-12-14 |
| Fish Audio S3 Pro | $15 | $15/1M UTF-8 bytes | docs.fish.audio pricing (12-02) | recommended flagship; s3-pro-free is $0 under fair-use |
| Mistral Voxtral TTS 3 | $13 | $13/1M | docs.mistral.ai/inference/pricing (12-26) | Voxtral Mini TTS 3.1 (2026-12-21) also $13/1M |
| xAI TTS | $15 | $15/1M chars | TR (10-30) | |
| AssemblyAI TTS-1 | $15 | $15/1M | TR | flat, all voices |
| Soniox tts-rt-v2 | ≈$14.1 | ≈$0.70/hr of speech | PC | |
| StepFun stepaudio-3-tts | $36 (≈$18 EN) | $0.36/10k chars, 2 EN letters = 1 char | TR | |
| Smallest Lightning v3.1 Pro | $19.5 | $0.195/10k | TR | |
| Deepgram Flux TTS | $45 | $0.045/1k | TR | |
| MAI-Voice-2.1 | $22 | $22/1M on OpenRouter; ≈$1.19/generated hr on Azure | TR (10-30), PV | |
| VUI Luna | $15 | $15/1M weighted chars | vuilabs.ai/pricing (12-26) | Luna-TTS 1.5 rules; voice cloning included in org slots |
| OpenAI gpt-4o-mini-tts | ≈$17 | $0.60/1M text in + $12/1M audio out | TR, OpenAI docs (12-26) | ≈$0.015/min; retires 2027-01-06 (successor gpt-realtime-2.1-mini is Realtime API only) |
| OpenAI gpt-realtime-2.1 | token-priced | $4/1M text in, $64/1M audio out | PV | |
| Murf Falcon 2.1 | $10 | $0.01/1k | TR | /api page says "1¢/min", a mismatch |
| HeyGen Voice 1 | $30 | $30/1M direct | TR, AR (12-21) | $15/1M via OpenRouter; HeyGen help card lists $15/1M instant ($4 Turbo) |
| MiniMax speech-2.8-hd | $100 | $100/1M on OpenRouter (same as direct) | TR (10-30) | |
| Bland Speech v3 | $40 | $40/1M | TR | |
| Gradium | $35.9–57.8 | by plan | PC | |
| Async Flash v1.5 | ≈$9.3 | $0.50 per hour of generated audio | docs.async.com Billing & Pricing (10-30) | prepaid wallet; Pro v1.0 $1.00/hr |
| Palabra TTS | $9 | $0.009/1k chars | palabra.ai/pricing (12-26) | dropped from $12; $50 signup credit |
| Resemble Ultra | ≈$33 | $0.0005/s audio (Flex) | resemble.ai/pricing (12-26) | matches catalog.py |
| Voicefinder Voyager 1 | $80 | $0.08/1k API balance | voicefinder.io (12-26) | $0.06/1k launch ended 2026-12-18 |
| Phonic Merritt | — | not priced on its own | phonic.ai/pricing (11-23) | Phonic bills speech-to-speech minutes ($0.07/min Starter) |
| Boson AI Higgs TTS 3.1 | $14 | $0.014/1k chars | docs.boson.ai/pricing (12-03) | same rate for higgs-tts-3; generated audio free |
| Spero TTS | $20 | $20/1M chars | spero.audio/docs/pricing (12-26) | prepaid; $2 signup credit (Free Launch Week ended 2026-12-11) |
| Neuphonic NeuTTS-Max | $16.6–20 | $499/month for 30M chars · $5/month for 250k | neuphonic.com/pricing (12-29) | subscription only; free plan is 25k chars/month, non-commercial, no cloning |

Already collected: Fish Drama 3 web-app clips in `hosted/drama-3-webapp/` (fidelity check for the `drama3`
port). These are web-app clips, not API clips, and stay out of the hosted board.

Full roster sweep ≈ $1.25. Speed sampling (below) multiplies that ~5×; still under $10 total.

## How we test (why this differs from the big boards)

The big arenas let each vendor pick their best voice, use short, friendly prompts and publish no audio
or request bodies. Here:

1. **Same prompts as the local board**: the 6 canonical prompts, including p3 (long, numbers-heavy) and
   p4 (code read aloud), plus fr and es. No vendor-specific text normalization. A model that reads
   "pytest" badly gets scored on it.
2. **Default lens = the vendor's documented default voice**, pinned by voice id, default settings. The
   chosen voice id and every non-default parameter are written in the row. No hunting for each vendor's
   best voice.
3. **Cloning lens = one shared reference** for every provider (see open question 1), sent through each
   API's own instant-clone path. The clone id is recorded. A clone made in the vendor's own console or web
   app counts too; `NO_CLONE` is only for vendors with no self-serve cloning on our route.
4. **We call the APIs ourselves.** No vendor-submitted samples, Giggy included.
5. **3 takes per cell, all published.** No cherry-picking; failures (truncation, wrong language,
   silence) ship as defects, the same as the local board.
6. **Full provenance per clip**: the JSON sidecar `collect_hosted.py` already writes (endpoint,
   model id sent, request body, response headers, UTC time, key fingerprint, sha256, SR).
7. **Same scorers**: UTMOS / WER / SIM / Health on the Linux box, the same code as the local Scores lens.
   Clips are scored at their native SR, which goes in a column.

## Speed (its own table)

All timings are **measured from Eastern US** (Tym's home connection). Every hosted speed row and the
table header say so; no other location claims are made.

### Captured per call (in the clip's JSON sidecar)

Network phases, timed by the client so network can be separated from generation:

- `dns_ms`, `tcp_connect_ms`, `tls_ms`: connection setup. Measured on a **fresh connection every
  call** (no keep-alive reuse), so each call pays the same setup and the phases are comparable.
- `resolved_ip`, `http_version`, and any region/POP header the vendor returns (e.g. `cf-ray`,
  `x-amz-cf-pop`, `server`), so the endpoint we actually hit is on record.
- `ttfb_ms`: request fully sent → first response byte (headers).
- `ttfa_ms`: request sent → **first decoded audio sample** (not the first byte: a WAV header or JSON
  envelope isn't audio). Only on streaming endpoints; non-streaming APIs record `null`, never their total.
- `total_ms`: request sent → last byte.
- `audio_s` (decoded duration) and the implied `rtf = audio_s / (total_ms/1000)`.
- **Vendor-reported server timing** when the API exposes it (`server-timing`, `x-processing-ms`,
  `request-id`, usage/char counts in the body). Stored raw, never mixed with our numbers.
- `rtt_ms`: a TCP-connect probe to the same host just before each call (median of 3), as a
  per-call network baseline. `ttfa_ms - rtt_ms` approximates the vendor-side time to first audio.
- `utc`, `endpoint`, `streaming` (bool), request body, key fingerprint (already in the sidecar).

### Published (hosted speed table)

- **Time to first speech** (`ttfa_speech_ms`: first sample above −40 dBFS, so leading silence
  doesn't count) leads the table and is the speed ranking.
- **Total** and RTFx are shown as "delivery time, includes vendor pacing": some vendors (Deepgram,
  Soniox) send audio at roughly playback speed on purpose, so a 6 s clip takes 4–5 s to arrive
  even though first audio is ~200 ms. Never rank by Total/RTFx.
- **Transport**: each vendor runs on whichever of its paths gave the faster warm first speech in an
  A/B on 2026-10-30 (Gemini `streamGenerateContent`; Cartesia and AssemblyAI WebSocket; the rest
  HTTP). The transport is a column.
- Each is the **median over ≥10 calls spread across ≥3 days and different times of day**, with p90
  and the call count shown. Failed or errored calls are counted and shown (error rate), not dropped.
- Per-prompt for p1 (short) and p3 (long), since TTFA vs length is the interesting curve.
- Labelled with the date range and endpoint. The header says plainly that these are not comparable
  to the local speed tables.

## Cost column

List $/1M chars and the measured cost of one sweep, with the date the price was read. Prices change
(Gemini doubles in January), so the column carries its read date.

## Arena

**Built 2026-11-02.** Two new pools, `hosted-default` and `hosted-cloning`, each with its own Elo and vote counter. Take 1 of each prompt (one clip per prompt, as locally), board vendors only (`scripts/hosted/catalog.py`), slugs namespaced `hosted:<slug>` so no ranking row or reveal can collide with a local model. Same
gates, nonce and Turnstile as the local pools. Pairs are drawn only within a pool. Clips go through
`build_manifest.py` from `hosted/`, with `HOLD_CLIPS` available as on the local pools.

## Code

- `scripts/collect_hosted.py` → a provider-adapter layout: one small `synth()` per provider returning
  `(audio, request_logged, headers, ttfa, total)`, sharing `save()` / the sidecar / the CLI. Add `--stream`
  for TTFA and `--runs`.
- `scripts/hosted/keys.py` → API keys come from a 1Password item named by `TTS_BENCH_OP_ITEM` (the item
  name, or `op://<vault>/<item>`; `TTS_BENCH_OP_VAULT` and `TTS_BENCH_OP_ACCOUNT` are optional and are passed
  to `op` only when set), cached DPAPI-encrypted (12 h for interactive runs; the unattended speed sampler accepts any age), and are
  never printed or written in plaintext. Sidecars carry an 8-char fingerprint at most. Never ask for a
  key in chat. (`scripts/run_hosted.ps1` is the older Fish-only DPAPI path.)
- `hosted/<model>/<lens>/p<N>_t<take>.wav` (+ `.json`). Results go to a separate `results_hosted/` CSV
  that `merge.py` never reads.
- `report.py` → a "Hosted" tab rendered from `results_hosted/` only.
- Publishing: rebuild with `publish.py --rebuild-pages`, which doesn't commit. It writes new
  `hosted/<slug>/` clip dirs and `hosted/_reference.wav` into `_gh-pages`, and they must be committed together with `hosted.html` and `listen.html`,
  or the clips 404. The rebuild also adds float-rounding noise to other pages; leave that out of the commit.
  Hosted is rebuilt only where the collector's `hosted/*/default/p1_t1.json` sidecars exist (the Windows
  collector); anywhere else the rebuild exits 0 and leaves `hosted.html` untouched. The exit code proves nothing: if any hosted provider's
  import is missing (`httpx`, `websockets`, ...) it prints `skip hosted.html` and still exits 0, so check the
  output for that line.
- Every adapter gets a `--probe` like Fish's: confirm the model id we send is the model we get (Fish
  silently falls back to its default on an unknown id), and that the response is the expected SR/format.

## Before anything is published

- **ToS per provider.** Check that publishing generated clips (and benchmarking) is allowed. Recorded
  per provider in this doc before its clips go live.
- **ToS read 2026-11-01** (vendor terms pages; a reading, not legal advice):
  - **Prohibit benchmarking/competitive analysis:** AssemblyAI ("engage in competitive analysis or
    benchmarking"; **AssemblyAI gave explicit permission to publish, 2026-11-03**), Deepgram ("benchmarking and other competitive analysis"), HeyGen ("benchmarking,
    comparative or competitive purposes"), Smallest.ai ("benchmarking or competitive analysis"),
    Soniox (no "benchmark ... except for internal evaluation").
  - **Unclear:** Murf ("monitor ... performance ... for any competitive purpose"), xAI (enterprise
    terms 403), StepFun (no terms found), OpenAI (usage policy allowing benchmarking is marked
    effective 2026-11-20).
  - **No clause found:** the other 15 have no benchmark clause. Conditions: AI disclosure where law
    requires it (ElevenLabs, Rime, Giggy, Microsoft, xAI); paid plan for Fish and ElevenLabs.
    Every vendor that mentions cloning requires the speaker's consent.
  - **Voicefinder, read 2026-11-18** (voicefinder.io/legal/terms-ai, Spanish): no benchmarking clause.
    7.3 forbids removing its AI marks or metadata (so clips keep the C2PA chunk), training models on its
    output and building "competing products" such as voice banks or datasets; 7.1 limits Free-plan output
    to personal, non-commercial use; 7.7 requires the speaker's consent to clone. **Cleared with
    Voicefinder's owner directly (Tym, 2026-11-18).**
  - **Phonic, read 2026-11-23** (phonic.ai/legal/terms-of-service, effective 2025-06-15): no
    benchmarking clause. Its Starter Grant terms 8.3 do bar using grant credit "primarily for the
    purpose of benchmarking"; that binds grant credit only (an application program), not the
    ordinary account. Published Outputs need
    attribution to Phonic unless the plan allows commercial use; the linked AUP URL returned 404.
  - **Boson AI, checked 2026-12-03:** `boson.ai/terms` is served through a Termly JS embed
    (unreadable via plain HTTP); `voice.boson.ai/demo/terms-of-service` grants output ownership with
    no benchmark clause, and the Higgs open-weights license explicitly permits non-commercial
    benchmarking; published under the 2026-11-01 policy below (pull if Boson objects).
  - **Spero, read 2026-12-04** (spero.audio/terms, effective 2026-12-04): no benchmarking ban (Acceptable Use prohibits only "misrepresent[ing] benchmark results"). Grants commercial output rights with no ownership claim; requires clear AI-generated disclosure where law or platform rules require it or a reasonable listener might think the audio is human (responses carry `X-Disclosure: AI-generated audio`). Public TTS API uses catalog voices only (no voice cloning).
  - **Neuphonic, read 2026-12-29** (neuphonic.com/legal/terms-of-service and acceptable-use-policy): no
    benchmarking clause found. You own the Output and may publish it at your own risk; free accounts are
    non-commercial only (the default-voice clips were made on a free account, the clones on a paid plan). The AUP bars using the Platform to build a
    competing service, or outputs to train or improve AI models. Cloning needs the speaker's consent.
  - **Decided 2026-11-01 (Tym): publish all vendors**, after the cloning lens is done; pull any vendor that objects.
- **Cloning consent.** See open question 1; several vendors require you to attest you have rights to
  the cloned voice.

## Open questions (Tym)

1. **Cloning reference — DECIDED 2026-10-28: not the house reference** (Chris Hemsworth; vendors require
   a rights/consent attestation we can't give for a celebrity). A new consented sample is needed.
   `reference/tym.wav` is only 13.6 s, under Gemini's 30 s minimum and ElevenLabs' recommended 1–2 min.
   Proposed: record ~90 s of Tym reading neutral prose (not the bench prompts), 48 kHz mono, quiet room,
   no music, with a verbatim transcript. Cut at sentence boundaries into a 15 s and a 30 s version with
   matching transcripts; each provider gets the longest it accepts, recorded in the sidecar. **Kept on purpose (Tym 2026-11-01):** the lens measures how well each product can clone, and some need more audio for a good clone, so one shared length would be unfair to them. The page states that sample lengths differ per product and shows each row's length.
   Store it as `reference/hosted_clone{,_15s,_30s}.{wav,txt}`.
   **Re-recorded 2026-11-02 (v2).** The first recording was made with the mic's "Deep" EQ preset, which
   boosted low-mids and rolled off the highs (12–16 kHz about 17 dB lower than the new take), so every
   clone inherited the muffle. It was re-recorded on a flat low-cut EQ, and all 19 clones were re-made from it and re-scored.
   Two test clones (Cartesia, ElevenLabs) were checked by ear first and judged clearly cleaner. Cuts are
   contiguous from the start and end on a sentence pause: 14.1 / 24.8 / 58.3 / 112.5 s, plus a 9.9 s
   mid-passage cut for StepFun. Mean cloning SIM went from 0.673 to 0.700 (14 of 19 vendors up),
   each lens scored against its own recording. The v1 cuts are kept locally in `reference/_v1/`.
   **Scores page view (2026-11-02, Tym):** hosted default-voice rows can be shown on the Scores page
   behind a Local / Hosted / Both switch (Local by default). Both sides use one definition: the mean
   of UTMOS / WER over every scored clip (hosted: 3 takes of each prompt). Cloning is not mixed:
   the reference voices differ, so SIM does not compare. Speed and price stay on hosted.html.
   **Published unnamed (2026-10-29):** the page labels it "Reference voice" only; no speaker name in the
   page, sidecars, filenames or commit messages.
2. **Grok TTS**: confirm which product/model id you mean (AA lists "SpaceXAI TTS").
3. **Eleven v4 (non-Turbo)**: your list has Turbo only. Include v4 at $80, or Turbo only?
4. **Reply on issue #14**: tell Giggy they're in, we call their API ourselves with our prompts, and point
   them to this doc once it's public?

## Order of work

1. Answer the open questions; Tym enters keys (DPAPI, own terminal).
2. Refactor the collector into adapters; `--probe` each provider; check ToS.
3. One sweep per provider (both lenses, 3 takes) → score on Linux → Listen for audio, Hosted APIs for measurements.
4. Speed sampling over ≥3 days → hosted speed table.
5. Arena pools.
