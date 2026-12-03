"""Boson AI Higgs TTS 3.1 over HTTP (docs.boson.ai, read 2026-12-03).

- Model: `higgs-tts-3.1` on POST https://api.boson.ai/v1/audio/speech (and WebSocket
  wss://api.boson.ai/v1/audio/speech/live in ws.py).
- 197 languages documented (101 benchmarked at WER/CER < 5, including en, fr, es). The optional
  `language` field sets text normalization and requires ISO 639-3 three-letter codes (`eng`,
  `fra`, `spa`); two-letter ISO 639-1 codes return 400 `invalid_field_value`.
- Default voice: `louise` (explicit OpenAPI default on both POST /v1/audio/speech and
  wss://api.boson.ai/v1/audio/speech/live when omitted without `ref_audio`). Speaks all
  languages.
- Streaming output: `stream: true` with `response_format: "pcm"` delivers raw 16-bit signed
  little-endian mono PCM at 24 kHz with no framing; chunks vary in size and may split mid-sample
  (core.to_wav receives the joined byte stream). HTTP streaming is not paced; in a 5-call warm A/B
  (2026-12-03), HTTP and WebSocket were close on first speech (236 vs 220 ms median) while HTTP
  delivered faster (3.4 s vs 5.1 s paced), so the board keeps HTTP and samples both.
- Model verification (2026-12-03): an unknown model id returns HTTP 403, `higgs-tts-3` rejects
  3.1-only preset `becky` with HTTP 400 while `higgs-tts-3.1` accepts it, and `GET
  /v1/audio/voices/louise` returns 200.
- Pricing: $0.014 / 1K input characters ($14 / 1M chars, generated audio free).
- Cloning: POST /v1/audio/voices creates a reusable account voice_id (multipart/form-data,
  <=10 MB, min 3 s, 5-30 s recommended; audio over 30 s is cut to 30 s and its transcript
  ignored). Uses the 24.8 s cut (`30`) with `ref_text`. See clone.py.
"""

from ..core import Adapter


class BosonHiggs31(Adapter):
    slug = "boson_higgs31"
    provider = "boson"
    vendor = "Boson AI"
    model = "higgs-tts-3.1"
    langs = {"en", "fr", "es"}
    streaming = True
    fmt = "pcm16"
    sr = 24000
    raw_pcm = True
    params = {"response_format": "pcm", "stream": True}
    VOICE = "louise"
    LANG = {"en": "eng", "fr": "fra", "es": "spa"}

    def voice(self, lang):
        return self.VOICE

    def on_headers(self, headers):
        ct = headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if ct and ct not in ("audio/pcm", "application/octet-stream"):
            raise RuntimeError(f"{self.slug}: expected audio/pcm, got {ct!r}")

    def request(self, text, lang, voice):
        return dict(
            method="POST",
            url="https://api.boson.ai/v1/audio/speech",
            headers={"Authorization": f"Bearer {self.key}"},
            json={
                "model": self.model,
                "input": text,
                "voice": voice,
                "language": self.LANG[lang],
                "response_format": "pcm",
                "stream": True,
            },
        )
