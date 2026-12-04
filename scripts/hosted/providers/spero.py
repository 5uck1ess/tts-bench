"""Spero TTS (spero-v1) over HTTP streaming (spero.audio/docs/speech, read 2026-12-04).

- Model: `spero-v1` on POST https://api.spero.audio/v1/audio/speech (OpenAI-compatible JSON).
  GET /v1/models lists `spero-v1` as the sole TTS model; GET /v1/voices lists `spero-f1`
  (female, US English, file + stream) and `spero-m1` (male, US English, file only; stream=true
  returns HTTP 400).
- Model verification (2026-12-04): an unknown model id (`spero-nonexistent`) returns HTTP 400
  `invalid_request` ("Unknown model. Use `spero-v1`."); valid responses echo `X-Model: spero-v1`
  and `X-Voice: spero-f1`.
- Languages: English (`en`) only.
- Default voice: `spero-f1` (documented quickstart voice and the only voice supporting
  `stream: true`).
- Streaming output: `stream: true` with `response_format: "pcm"` delivers chunked 16-bit signed
  little-endian mono PCM at 24 kHz (`Content-Type: audio/pcm;rate=24000;channels=1`), raw
  headerless PCM (`raw_pcm = True` so legitimate PCM starting with `b"RIFF"` is preserved,
  while `on_headers` strictly requires `audio/pcm` and rejects container/octet-stream types).
  Streaming input limits: 1 paragraph, max 600 chars; `speed` and `sample_rate` cannot be
  combined with `stream: true`.
- Cloning: none. Spero ToS states the public TTS API uses catalog voices only and does not
  accept reference audio for voice cloning.
- Pricing: $20.00 / 1M input characters ($0.00002/char), prepaid ($2.00 free signup credit;
  Free Launch Week $0 promo 2026-12-04 17:00 UTC to 2026-12-11 17:00 UTC).
"""

from ..core import Adapter


class SperoV1(Adapter):
    slug = "spero_v1"
    provider = "spero"
    vendor = "Spero"
    model = "spero-v1"
    langs = {"en"}
    streaming = True
    fmt = "pcm16"
    sr = 24000
    raw_pcm = True
    params = {"response_format": "pcm", "stream": True}
    VOICE = "spero-f1"
    ECHO_HEADERS = frozenset({
        "x-request-id",
        "x-model",
        "x-voice",
        "x-characters",
        "x-cost-usd",
        "x-queue-wait-ms",
        "x-disclosure",
        "x-audio-seconds",
    })

    def voice(self, lang):
        return self.VOICE

    def on_headers(self, headers):
        self.sr = type(self).sr
        raw = next((v for k, v in headers.items() if k.lower() == "content-type"), "")
        parts = raw.split(";")
        mt = parts[0].strip().lower()
        if mt != "audio/pcm":
            raise RuntimeError(f"{self.slug}: expected audio/pcm, got {mt!r}")
        for part in parts[1:]:
            if "=" not in part:
                continue
            k, v = part.split("=", 1)
            k = k.strip().lower()
            v = v.strip()
            if len(v) >= 2 and v[0] == '"' and v[-1] == '"':
                v = v[1:-1]
            if k == "rate":
                try:
                    rate = int(v)
                except ValueError as e:
                    raise RuntimeError(f"{self.slug}: invalid audio/pcm rate {v!r}") from e
                if rate <= 0:
                    raise RuntimeError(f"{self.slug}: invalid audio/pcm rate {rate}")
                self.sr = rate
            elif k == "channels":
                try:
                    ch = int(v)
                except ValueError as e:
                    raise RuntimeError(f"{self.slug}: invalid audio/pcm channels {v!r}") from e
                if ch != 1:
                    raise RuntimeError(f"{self.slug}: expected mono audio/pcm, got channels={ch}")

    def request(self, text, lang, voice):
        return dict(
            method="POST",
            url="https://api.spero.audio/v1/audio/speech",
            headers={"Authorization": f"Bearer {self.key}"},
            json={
                "model": self.model,
                "input": text,
                "voice": voice,
                "response_format": "pcm",
                "stream": True,
            },
        )

    def echo(self, headers, body_meta):
        out = super().echo(headers, body_meta)
        out.update({k: v for k, v in headers.items() if k.lower() in self.ECHO_HEADERS})
        return out
