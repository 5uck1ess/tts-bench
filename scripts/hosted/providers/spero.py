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
  while `on_headers` enforces `audio/pcm` at 24 kHz mono and matching `X-Model`/`X-Voice`,
  `audio_chunks` yields incoming chunks immediately to preserve true arrival timing while
  sniffing the stream prefix to reject recognised audio containers including tagless MP3, and
  `echo()` redacts `self.key` from any echoed response header).
  Streaming input limits: 1 paragraph, max 600 chars; `speed` and `sample_rate` cannot be
  combined with `stream: true`.
- Cloning: none. Spero ToS states the public TTS API uses catalog voices only and does not
  accept reference audio for voice cloning.
- Pricing: $20.00 / 1M input characters ($0.00002/char), prepaid ($2.00 free signup credit;
  Free Launch Week $0 promo 2026-12-04 17:00 UTC to 2026-12-11 17:00 UTC).
"""

from ..core import Adapter, scrub_key
from .phonic import _FREE, MAX_BODY, _is_mpeg, _mpeg_frame_len

_W64_RIFF = bytes.fromhex("726966662e91cf11a5d628db04c10000")
_SNIFF_BYTES = 16384  # >= 16-byte headers and >= 3 max-size standard MPEG frames


def _has_container_header(b):
    """True when b starts with a recognised audio container header (structure-checked)."""
    if len(b) >= 12 and b[:4] in (b"RIFF", b"RIFX", b"RF64", b"BW64") and b[8:12] == b"WAVE":
        return True
    if len(b) >= 16 and b[:16] == _W64_RIFF:
        return True
    if len(b) >= 12 and b[:4] == b"FORM" and b[8:12] in (b"AIFF", b"AIFC"):
        return True
    if len(b) >= 6 and b[:4] == b"OggS" and b[4] == 0 and b[5] in (0, 2):
        return True
    if len(b) >= 8 and b[:4] == b"fLaC" and (b[4] & 0x7F) == 0 and b[5:8] == b"\x00\x00\x22":
        return True
    if (
        len(b) >= 10
        and b[:3] == b"ID3"
        and b[3] in (2, 3, 4)
        and b[4] != 0xFF
        and all(x < 0x80 for x in b[6:10])
    ):
        return True
    return False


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
        expected_sr = type(self).sr
        self.sr = expected_sr
        hdr = {k.lower(): v for k, v in headers.items()}
        raw = hdr.get("content-type", "")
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
                    raise RuntimeError(
                        f"{self.slug}: invalid audio/pcm rate {scrub_key(v, self.key)!r}"
                    ) from e
                if rate != expected_sr:
                    raise RuntimeError(
                        f"{self.slug}: expected {expected_sr} Hz audio/pcm, got rate={rate}"
                    )
            elif k == "channels":
                try:
                    ch = int(v)
                except ValueError as e:
                    raise RuntimeError(
                        f"{self.slug}: invalid audio/pcm channels {scrub_key(v, self.key)!r}"
                    ) from e
                if ch != 1:
                    raise RuntimeError(f"{self.slug}: expected mono audio/pcm, got channels={ch}")
        if "x-model" in hdr:
            got_model = hdr["x-model"].strip()
            if got_model != self.model:
                raise RuntimeError(
                    f"{self.slug}: expected X-Model={self.model!r}, "
                    f"got {scrub_key(got_model, self.key)!r}"
                )
        if "x-voice" in hdr:
            got_voice = hdr["x-voice"].strip()
            if got_voice != self.VOICE:
                raise RuntimeError(
                    f"{self.slug}: expected X-Voice={self.VOICE!r}, "
                    f"got {scrub_key(got_voice, self.key)!r}"
                )

    def audio_chunks(self, raw_iter):
        head = bytearray()
        free_mpeg = False
        header_checked = False
        for chunk in raw_iter:
            if not chunk:
                continue
            limit = MAX_BODY if free_mpeg else _SNIFF_BYTES
            added = 0
            if len(head) < limit:
                take = chunk[: limit - len(head)]
                head += take
                added = len(take)
            if not free_mpeg and len(head) >= 4 and _mpeg_frame_len(head, 0) == _FREE:
                free_mpeg = True
                if added < len(chunk) and len(head) < MAX_BODY:
                    head += chunk[added : added + (MAX_BODY - len(head))]
            if not header_checked and len(head) >= 16:
                if _has_container_header(head):
                    raise RuntimeError(
                        f"{self.slug}: got an audio container, expected headerless PCM16"
                    )
                header_checked = True
            yield chunk
        if head:
            sample = bytes(head)
            if _has_container_header(sample) or _is_mpeg(sample):
                raise RuntimeError(
                    f"{self.slug}: got an audio container, expected headerless PCM16"
                )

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
        return {k: scrub_key(str(v), self.key) for k, v in out.items()}
