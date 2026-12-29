"""Neuphonic NeuTTS-Max (docs.neuphonic.com, read 2026-12-29). This is the HTTP server-sent-events
transport; the board runs the WebSocket twin in ws.py, which was faster to first speech in a 10-call
warm A/B (2026-12-29, median 73 vs 229 ms).

- POST https://api.neuphonic.com/sse/speak/{lang}, key in `X-API-KEY`. Each event is JSON with
  base64 PCM16 mono in `data.audio` (24 kHz asked for explicitly).
- Model: the API takes no model id. The docs say every voice on the cloud API runs on NeuTTS-Max,
  and an unknown `model` field is ignored (probed 2026-12-29), so Neuphonic picks the version.
- Voices are tied to a language: with a `voice_id`, speech is in that voice's own language whatever
  `{lang}` says. So each language gets its own voice, the one `GET /voices` flags `default: true`:
  Paul (en, also the quickstart voice), Camille (fr), Alois (es, Peruvian).
- Errors: a bad request is HTTP 400 with an `errors` event; one can also arrive inside a 200 stream,
  so every event's own `status_code` is checked.
- Cloning: POST /voices, a sample over 3 s and at most 10 s. See clone.py.
"""

import base64

from ..core import Adapter, json_lines


class NeuTTSMax(Adapter):
    slug = "neutts_max"
    provider = "neuphonic"
    vendor = "Neuphonic"
    model = "neutts-max"
    langs = {"en", "fr", "es"}
    streaming = True
    fmt = "pcm16"
    sr = 24000
    raw_pcm = True
    params = {"sampling_rate": 24000, "encoding": "pcm_linear"}
    VOICES = {"en": "59f9cb97-c00f-44c5-ad52-f43b52ae8378",  # Paul
              "fr": "0049e0f3-5506-4f29-9c44-344ed5a9c7c2",  # Camille
              "es": "9b5af8fb-3720-425c-8bca-ce01a2b02b29"}  # Alois

    def voice(self, lang):
        return self.VOICES[lang]

    def request(self, text, lang, voice):
        return dict(method="POST", url=f"https://api.neuphonic.com/sse/speak/{lang}",
                    headers={"X-API-KEY": self.key, "Accept": "text/event-stream"},
                    json={"text": text, "voice_id": voice, **self.params})

    def pcm(self, event):
        """The audio bytes of one SSE event or socket message (b"" if it carries none)."""
        if event.get("errors") or event.get("status_code", 200) != 200:
            raise RuntimeError(f"{self.slug}: {event.get('status_code')}: {event.get('errors')}")
        d = event.get("data") or {}
        if not d.get("audio"):
            return b""
        if int(d.get("sampling_rate") or self.sr) != self.sr:
            raise RuntimeError(f"{self.slug}: asked for {self.sr} Hz, got {d['sampling_rate']}")
        return base64.b64decode(d["audio"])

    def audio_chunks(self, raw_iter):
        for event in json_lines(raw_iter):
            yield self.pcm(event)
