"""Shared harness for hosted-API collection (see docs/hosted.md).

An adapter describes one request and the audio it returns; this module sends it, times it and
saves the clip plus two sidecars:

- public  hosted/<model>/<lens>/p<N>_t<take>.json: provider, model id sent, voice, non-default
  params, text/audio hashes, format, timings. No request body, no headers, no reference audio.
- private hosted/_private/<model>/<lens>/p<N>_t<take>.json: full request body (minus any audio)
  and response headers, for debugging. Never published.

Timing contract (same for every provider):
- One httpx.Client per provider run. The first call is `cold` (pays DNS/TCP/TLS), later calls
  reuse the connection and are `warm`. Each sidecar says which.
- All times are ms from the moment the request is handed to the client.
- ttfa_ms: first chunk that carries audio bytes (iter_raw, no read buffer). Only meaningful when
  the adapter is a streaming endpoint; non-streaming adapters record ttfa_ms = null.
- Phases (tcp incl. DNS, tls, request sent, headers received) come from httpcore's trace hook
  and go in the private sidecar.
- Measured from Eastern US (Tym's home connection). No other location claims.
"""

import hashlib
import io
import json
import time
import wave
import zlib
from datetime import datetime, timezone
from pathlib import Path

import httpx

from . import keys

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "hosted"
PRIVATE = OUT / "_private"


class Adapter:
    """Subclass per provider/model. Fill the class attributes and request()."""

    slug = ""          # row id, e.g. "eleven_v4"
    provider = ""      # key field in 1Password, e.g. "elevenlabs"
    vendor = ""        # display, e.g. "ElevenLabs"
    model = ""         # model id sent to the API
    route = "direct"   # or "openrouter"
    langs = {"en"}     # languages the vendor documents for this model
    streaming = True   # True = progressive audio, ttfa is meaningful
    fmt = "pcm16"      # "pcm16" (headerless, needs sr) | "wav" | "mp3"
    sr = 24000
    params = {}        # non-default parameters we send, recorded in the public sidecar
    min_interval = 0.0  # seconds between request starts, for vendors with tight rate limits
    _last_start = 0.0
    # Cloning lens. clone_kind: None (no API cloning) | "voice_id" (create_clone() returns an id,
    # cached in _private/clones.json) | "inline" (request() sends self.clone_ref every call).
    # clone_cut: which reference cut to send (REFS key) -- the longest the vendor accepts.
    clone_kind = None
    clone_cut = "30"
    clone_ref = None   # set by prepare_clone: dict(cut, path, text, seconds, wav bytes)
    clone_per_lang = False  # True = create_clone() returns {lang: voice id}, one per clone_langs
    clone_langs = None  # languages the cloned voice is documented for; None = same as langs
    # True = save the vendor's WAV byte-for-byte instead of re-encoding it. For vendors whose
    # terms forbid stripping embedded AI marks/metadata (Voicefinder's C2PA chunk): to_wav()
    # still decodes it for the duration/SR checks, but the file on disk is what the vendor sent.
    keep_bytes = False
    # True = the adapter guarantees headerless PCM (it rejects container bodies itself), so
    # to_wav() must not sniff a leading b"RIFF": real PCM can start with those bytes.
    raw_pcm = False

    def create_clone(self, client, ref):
        """Create a cloned voice from `ref` (see prepare_clone) and return its voice id, or
        {lang: voice id} when the vendor needs one voice per language."""
        raise NotImplementedError

    def __init__(self, key):
        self.key = key

    def voice(self, lang):
        """Voice id for the default lens. Rule (docs/hosted.md): the voice in the vendor's own
        TTS quickstart; if it can't speak `lang`, the first voice the vendor's catalog lists
        for that language."""
        raise NotImplementedError

    def request(self, text, lang, voice):
        """Return dict(method, url, headers, json|content, params)."""
        raise NotImplementedError

    def audio_chunks(self, raw_iter):
        """Turn the raw response body into audio bytes. Default: passthrough."""
        yield from raw_iter

    def on_headers(self, headers):
        """Hook for vendors that report the sample rate in a response header."""

    def model_sent(self, lang):
        """Model id actually sent for this language (Deepgram encodes voice+lang in it)."""
        return self.model

    def echo(self, headers, body_meta):
        """Vendor-reported identity/timing worth keeping in the public sidecar."""
        keep = ("request-id", "x-request-id", "server-timing", "x-model", "openai-model",
                "x-processing-ms", "history-item-id", "character-cost", "x-character-count")
        return {k: v for k, v in headers.items() if k.lower() in keep}


def json_lines(raw_iter):
    """Yield parsed JSON objects from an SSE (`data: {...}`) or NDJSON byte stream."""
    buf = b""
    for chunk in raw_iter:
        buf += chunk
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            line = line.strip()
            if line.startswith(b"data:"):
                line = line[5:].strip()
            if not line or line == b"[DONE]" or line.startswith((b"event:", b"id:", b":")):
                continue
            try:
                yield json.loads(line)
            except ValueError:
                continue
    if buf.strip():
        line = buf.strip()
        if line.startswith(b"data:"):
            line = line[5:].strip()
        try:
            yield json.loads(line)
        except ValueError:
            pass


def _trace(marks, t0):
    def cb(event, info):
        if event.endswith(".complete") or event.endswith(".started"):
            marks.setdefault(event, round((time.perf_counter() - t0) * 1000, 1))
    return cb


def wav_data_offset(data):
    """Byte offset where a RIFF/WAVE body's `data` chunk payload starts, found by walking the chunk
    list (id + little-endian size) from byte 12. A bare `find(b"data")` is wrong: a chunk before the
    audio (Resemble's stream sends cue/LIST metadata first) can contain those four bytes, and the
    metadata would then be read as samples. Returns None until the header has fully arrived."""
    return _wav_walk(data)[0]


def _wav_walk(data):
    """(data payload offset or None, sample rate from the `fmt ` chunk or None, payload end).
    The end honours the data chunk's declared size, so chunks after the audio (a trailing LIST)
    are never read as samples; a streamed placeholder size (0, 0xFFFFFFFF, or past the bytes we
    have) means "to the end of the body"."""
    i, rate = 12, None
    while i + 8 <= len(data):
        cid, size = data[i:i + 4], int.from_bytes(data[i + 4:i + 8], "little")
        if cid == b"fmt " and i + 16 <= len(data):
            rate = int.from_bytes(data[i + 12:i + 16], "little")
        if cid == b"data":
            start = i + 8
            end = start + size if 0 < size < 0xFFFFFFFF and start + size <= len(data) else len(data)
            return start, rate, end
        i += 8 + size + (size & 1)
    return None, rate, len(data)


def to_wav(data, fmt, sr, raw_pcm=False):
    """Return (wav_bytes, sr, duration_s). pcm16 gets a header; wav/mp3 are decoded to check."""
    if fmt == "pcm_f32":
        import numpy as np
        f = np.frombuffer(data[:len(data) // 4 * 4], dtype="<f4")
        data = (np.clip(f, -1.0, 1.0) * 32767).astype("<i2").tobytes()
        fmt = "pcm16"
    if fmt == "pcm16" and not raw_pcm and data[:4] == b"RIFF":  # vendor wrapped it in WAV
        head, rate, end = _wav_walk(data)
        if head is None:
            raise RuntimeError("WAV stream ended before its data chunk")
        data, sr = data[head:end], rate or sr  # the data chunk's PCM only
    if fmt == "pcm16":
        if len(data) % 2:
            data = data[:-1]
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sr)
            w.writeframes(data)
        return buf.getvalue(), sr, len(data) / 2 / sr
    import soundfile as sf
    audio, rate = sf.read(io.BytesIO(data), dtype="int16")
    buf = io.BytesIO()
    sf.write(buf, audio, rate, format="WAV", subtype="PCM_16")
    return buf.getvalue(), rate, len(audio) / rate


SPEECH_THRESHOLD = 0.01  # |sample| as a fraction of full scale (-40 dBFS)


def _first_speech_ms(data, fmt, arrivals, raw_pcm=False):
    """Arrival time of the chunk holding the first sample above SPEECH_THRESHOLD, so a vendor
    that streams leading silence early doesn't get credit for it. None for mp3 (not decodable
    per byte offset)."""
    import numpy as np
    head = 0
    if fmt == "pcm16" and not raw_pcm and data[:4] == b"RIFF":  # Deepgram / Resemble wrap PCM16 in WAV
        head, _, end = _wav_walk(data)
        if head is None:
            return None
        data = data[:end]  # arrival offsets stay valid: only bytes after the audio are cut
    if fmt == "pcm16":
        body = data[head:]
        a, width = np.frombuffer(body[:len(body) // 2 * 2], dtype="<i2") / 32768.0, 2
    elif fmt == "pcm_f32":
        a, width = np.frombuffer(data[:len(data) // 4 * 4], dtype="<f4"), 4
    else:
        return None
    hits = np.flatnonzero(np.abs(a) > SPEECH_THRESHOLD)
    if not hits.size:
        return None
    off = head + int(hits[0]) * width
    for end, ms in arrivals:
        if off < end:
            return round(ms, 1)
    return None


class CallTimeout(RuntimeError):
    """The call passed MAX_CALL_S."""


def scrub_key(msg, key):
    if isinstance(key, str) and len(key) >= 8 and key in msg:
        return msg.replace(key, "[redacted]")
    return msg


def _scrub_exc(e, ad):
    key = getattr(ad, "key", None)
    msg = str(e)
    clean = scrub_key(msg, key)
    if clean != msg:
        return (type(e)(clean) if isinstance(e, RuntimeError)
                else RuntimeError(f"{type(e).__name__}: {clean}"))
    return None


def synth(client, ad, text, lang):
    """One timed call. Any error message is scrubbed of the adapter's API key: diagnostics can
    echo response bodies, and the collector/sampler write errors to published files."""
    try:
        return _synth(client, ad, text, lang)
    except Exception as e:
        scrubbed = _scrub_exc(e, ad)
        if scrubbed is not None:
            raise scrubbed from None
        raise


def _synth(client, ad, text, lang):
    # Rate-limit pacing happens before the clock starts, so it never lands in a timing.
    wait = ad._last_start + ad.min_interval - time.monotonic()
    if wait > 0:
        time.sleep(wait)
    ad._last_start = time.monotonic()
    if hasattr(ad, "synth_ws"):  # WebSocket-only vendors time their own session
        return ad.synth_ws(text, lang)
    voice = ad.voice(lang)
    req = ad.request(text, lang, voice)
    marks = {}
    t0 = time.perf_counter()
    ttfa = None
    chunks = []
    with client.stream(req["method"], req["url"], headers=req.get("headers"),
                       params=req.get("params"), json=req.get("json"),
                       content=req.get("content"),
                       extensions={"trace": _trace(marks, t0)}) as r:
        t_headers = (time.perf_counter() - t0) * 1000
        if r.status_code != 200:
            body = head(r, 600)
            raise RuntimeError(f"{ad.slug}: HTTP {r.status_code}: {body!r}")
        ctype = r.headers.get("content-type", "")
        if type(ad).audio_chunks is Adapter.audio_chunks and ("json" in ctype or "text/" in ctype):
            # A raw-audio adapter got a JSON/text body with HTTP 200: an error envelope, not audio.
            raise RuntimeError(f"{ad.slug}: expected audio, got {ctype}: {head(r, 300)!r}")
        ad.on_headers(r.headers)
        # iter_bytes = as-received chunks with Content-Encoding (gzip on Gemini's SSE) decoded;
        # iter_raw would hand back compressed bytes. Neither applies a fixed read size.
        arrivals = []  # (byte offset where the chunk ends, arrival ms)
        nbytes = 0
        try:
            for chunk in ad.audio_chunks(bounded(r.iter_bytes(), t0, ad.slug)):
                if chunk:
                    now = (time.perf_counter() - t0) * 1000
                    if ttfa is None:
                        ttfa = now
                    chunks.append(chunk)
                    nbytes += len(chunk)
                    guard(nbytes, t0, ad.slug)
                    arrivals.append((nbytes, now))
        except Exception as e:
            # A buffering adapter decodes after the last byte. If the call is past the deadline
            # by the time anything fails, the deadline is the result, whatever the decoder said.
            if isinstance(e, CallTimeout) or time.perf_counter() - t0 <= MAX_CALL_S:
                raise
            raise CallTimeout(f"{ad.slug}: call over {MAX_CALL_S} s, aborted") from e
        guard(nbytes, t0, ad.slug)  # also covers an adapter whose decode finished past the limit
        total = (time.perf_counter() - t0) * 1000
        headers = dict(r.headers)
        http_version = r.http_version
    data = b"".join(chunks)
    if not data:
        raise RuntimeError(f"{ad.slug}: empty audio")
    # Fresh connection iff httpcore opened a TCP connection for this request.
    cold = any(k.startswith("connection.connect_tcp") for k in marks)
    ttfa_speech = _first_speech_ms(data, ad.fmt, arrivals, raw_pcm=ad.raw_pcm) if ad.streaming else None
    return dict(voice=voice, req=req, data=data, marks=marks, headers=headers, cold=cold,
                ttfa_speech_ms=ttfa_speech,
                http_version=http_version, ttfb_ms=round(t_headers, 1),
                ttfa_ms=round(ttfa, 1) if ad.streaming and ttfa else None,
                total_ms=round(total, 1))


REF_DIR = ROOT / "reference"
# Cuts of the consented reference recording (published only as "Reference voice"). Each vendor
# gets the longest cut it accepts (Adapter.clone_cut); SIM is scored against "full".
REFS = {"10": "tym_hosted_10", "15": "tym_hosted_15", "30": "tym_hosted_30",
        "30_24k": "tym_hosted_30_24k", "60": "tym_hosted_60", "full": "tym_hosted_full"}
CLONES = PRIVATE / "clones.json"


def ref(cut):
    stem = REF_DIR / REFS[cut]
    data = stem.with_suffix(".wav").read_bytes()
    with wave.open(io.BytesIO(data)) as w:
        secs = w.getnframes() / w.getframerate()
    return dict(cut=cut, path=stem.with_suffix(".wav"), seconds=round(secs, 1), wav=data,
                text=stem.with_suffix(".txt").read_text(encoding="utf-8").strip())


def prepare_clone(client, ad, recreate=False):
    """Point `ad` at its cloned voice. voice_id adapters create the voice once and reuse the id
    (some vendors charge per clone); the instance's voice() then returns that id everywhere."""
    r = ref(ad.clone_cut)
    ad.clone_ref = r
    if ad.clone_kind == "inline":
        return None
    reg = json.loads(CLONES.read_text(encoding="utf-8")) if CLONES.exists() else {}
    hit = reg.get(ad.slug)
    if hit and getattr(ad, "clone_per_lang", False):
        # An entry without a voice for every language (e.g. a single English id cached before the
        # vendor went per-language) would speak a language with the wrong voice: make new ones.
        ids = hit.get("voice_id")
        if not isinstance(ids, dict) or not set(ad.clone_langs) <= set(ids):
            hit = None
    if hit and hit.get("cut") == r["cut"] and not recreate:
        vid = hit["voice_id"]
        # A console-made clone may have been trimmed in the vendor's UI (AssemblyAI: 24.8 s cut
        # -> 19 s); the registry's seconds is what the vendor got, so sidecars report that.
        if hit.get("seconds") is not None:
            ad.clone_ref = r = {**r, "seconds": hit["seconds"]}
    else:
        try:
            vid = ad.create_clone(client, r)
        except Exception as e:
            scrubbed = _scrub_exc(e, ad)
            if scrubbed is not None:
                raise scrubbed from None
            raise
        reg[ad.slug] = {"voice_id": vid, "cut": r["cut"], "seconds": r["seconds"],
                        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        CLONES.parent.mkdir(parents=True, exist_ok=True)
        CLONES.write_text(json.dumps(reg, indent=2), encoding="utf-8")
    # A dict = one cloned voice per language (vendors whose voices speak a single language).
    ad.voice = lambda lang, _v=vid: _v[lang] if isinstance(_v, dict) else _v
    return vid


def _scrub(obj):
    """Drop reference audio (base64 or bytes) from a logged request body."""
    if isinstance(obj, dict):
        return {k: _scrub(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_scrub(v) for v in obj]
    if isinstance(obj, (bytes, bytearray)) or (isinstance(obj, str) and len(obj) > 4000):
        return f"<{len(obj)} chars omitted>"
    return obj


def cell_status(ad, lens, pid, take):
    f = OUT / ad.slug / lens / f"p{pid}_t{take}.json"
    return json.loads(f.read_text(encoding="utf-8")).get("status") if f.exists() else None


def warmup(client, ad, text="Hello."):
    """Untimed, unsaved call so the sweep's timed calls all run on a warm connection.
    WebSocket adapters open one socket per language, so they warm each one."""
    langs = ad.clone_langs if ad.clone_ref and ad.clone_langs else ad.langs
    for lang in (sorted(langs) if hasattr(ad, "synth_ws") else ["en"]):
        try:
            synth(client, ad, text, lang)
        except Exception as e:
            print(f"{ad.slug:>18} warmup ({lang}) failed: {str(e)[:160]}")


def run_cell(client, ad, lens, pid, lang, text, take):
    name = f"p{pid}_t{take}"
    pub_dir = OUT / ad.slug / lens
    priv_dir = PRIVATE / ad.slug / lens
    pub_dir.mkdir(parents=True, exist_ok=True)
    priv_dir.mkdir(parents=True, exist_ok=True)
    for stale in (pub_dir / f"{name}.wav", priv_dir / f"{name}.json"):
        stale.unlink(missing_ok=True)
    base = {"model_row": ad.slug, "vendor": ad.vendor, "model_id_sent": ad.model_sent(lang),
            "route": ad.route, "lens": lens, "prompt_id": pid, "lang": lang, "take": take,
            "text_sha256": hashlib.sha256(text.encode()).hexdigest()[:16],
            "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "client_location": "Eastern US"}
    langs = ad.clone_langs if lens == "cloning" and ad.clone_langs else ad.langs
    if lang not in langs:
        base["status"] = "not_supported"
        (pub_dir / f"{name}.json").write_text(json.dumps(base, indent=2), encoding="utf-8")
        print(f"{ad.slug:>18} {lens:<8} p{pid} t{take}  not supported ({lang})")
        return base
    try:
        res = synth(client, ad, text, lang)
        wav, sr, dur = to_wav(res["data"], ad.fmt, ad.sr, raw_pcm=ad.raw_pcm)
        if ad.keep_bytes:
            if ad.fmt != "wav" or res["data"][:4] != b"RIFF":
                raise RuntimeError(f"{ad.slug}: keep_bytes needs a WAV body")
            wav = res["data"]
        if dur < 0.05:
            raise RuntimeError(f"{ad.slug}: {dur:.3f}s of audio")
    except Exception as e:  # published as a defect/error, never dropped
        base.update(status="error", error=str(e)[:400])
        (pub_dir / f"{name}.json").write_text(json.dumps(base, indent=2), encoding="utf-8")
        print(f"{ad.slug:>18} {lens:<8} p{pid} t{take}  ERROR {str(e)[:160]}")
        return base
    (pub_dir / f"{name}.wav").write_bytes(wav)
    total_s = res["total_ms"] / 1000
    base.update(
        status="ok", voice_id=res["voice"], params=ad.params, streaming=ad.streaming,
        format_received=ad.fmt, sample_rate=sr, duration_s=round(dur, 3),
        audio_sha256=hashlib.sha256(wav).hexdigest()[:16],
        connection="cold" if res["cold"] else "warm", http_version=res["http_version"],
        ttfa_ms=res["ttfa_ms"], ttfa_speech_ms=res["ttfa_speech_ms"],
        ttfb_ms=res["ttfb_ms"], total_ms=res["total_ms"],
        rtfx=round(dur / total_s, 2) if total_s else None,
        vendor_echo=ad.echo(res["headers"], None),
        key_fingerprint=keys.fingerprint(ad.key))
    if lens == "cloning":
        base.update(clone_kind=ad.clone_kind, ref_cut=ad.clone_ref["cut"],
                    ref_seconds=ad.clone_ref["seconds"])
    (pub_dir / f"{name}.json").write_text(json.dumps(base, indent=2), encoding="utf-8")
    req = _scrub({k: v for k, v in res["req"].items() if k not in ("headers", "content")})
    if req.get("params"):
        req["params"] = {k: v for k, v in req["params"].items() if "key" not in k.lower()}
    priv = dict(base, request=req, response_headers=res["headers"], phases_ms=res["marks"])
    (priv_dir / f"{name}.json").write_text(json.dumps(priv, indent=2), encoding="utf-8")
    ttfa = f"{res['ttfa_ms']:.0f}" if res["ttfa_ms"] else "-"
    sp = f"{res['ttfa_speech_ms']:.0f}" if res["ttfa_speech_ms"] else "-"
    print(f"{ad.slug:>18} {lens:<8} p{pid} t{take}  {dur:6.2f}s {sr}Hz  "
          f"ttfa {ttfa:>5}ms speech {sp:>5}ms total {res['total_ms']:6.0f}ms  "
          f"{base['connection']}")
    return base


# Ceilings for one synthesis call. The longest bench clip is ~30 s; at 48 kHz float32 that is
# ~6 MB, so 64 MB of audio or 5 minutes means the vendor is running away, not still speaking.
MAX_AUDIO_BYTES = 64 * 2**20
MAX_RAW_BYTES = 2 * MAX_AUDIO_BYTES  # wire bytes: base64/JSON envelopes inflate audio ~4/3
MAX_CALL_S = 300


def guard(nbytes, t0, slug, limit=None):
    """Raise once a call passes the byte or time ceiling. t0 is a perf_counter() start."""
    limit = limit or MAX_AUDIO_BYTES
    if nbytes > limit:
        raise RuntimeError(f"{slug}: response over {limit // 2**20} MB, aborted")
    if time.perf_counter() - t0 > MAX_CALL_S:
        raise CallTimeout(f"{slug}: call over {MAX_CALL_S} s, aborted")


def bounded(it, t0, slug, limit=None):
    """Pass chunks through, raising before the running total passes the ceilings."""
    limit = limit or MAX_RAW_BYTES
    n = 0
    for b in it:
        n += len(b)
        guard(n, t0, slug, limit)
        yield b


def head(r, n):
    """First n bytes of a streamed body without reading the rest of it."""
    out = b""
    for b in r.iter_bytes():
        out += b
        if len(out) >= n:
            break
    return out[:n]


class _BoundedStream(httpx.SyncByteStream):
    """Yields the decoded body; raises once decoded bytes or elapsed time pass the ceilings."""

    def __init__(self, inner, host, encoding):
        self._inner, self._host = inner, host
        wbits = {"gzip": 16 + zlib.MAX_WBITS, "deflate": zlib.MAX_WBITS}.get(encoding)
        self._z = zlib.decompressobj(wbits) if wbits else None

    def __iter__(self):
        t0, n = time.perf_counter(), 0
        for b in self._inner:
            if self._z is not None:
                # never inflate more than the remaining budget (+1 so overflow still trips)
                b = self._z.decompress(b, MAX_RAW_BYTES - n + 1)
            n += len(b)
            guard(n, t0, self._host, MAX_RAW_BYTES)
            if b:
                yield b
        if self._z is not None:
            tail = self._z.flush()
            n += len(tail)
            guard(n, t0, self._host, MAX_RAW_BYTES)
            if tail:
                yield tail

    def close(self):
        self._inner.close()


class BoundedTransport(httpx.HTTPTransport):
    """HTTPTransport whose response bodies stop at MAX_RAW_BYTES (decoded) / MAX_CALL_S."""

    def handle_request(self, request):
        r = super().handle_request(request)
        enc = r.headers.get("content-encoding", "identity").strip().lower()
        if enc not in ("", "identity", "gzip", "deflate"):
            r.close()
            raise RuntimeError(f"{request.url.host}: unsupported Content-Encoding {enc!r}")
        if enc in ("gzip", "deflate"):
            del r.headers["content-encoding"]  # decoded here, bounded; httpx must not re-inflate
        r.stream = _BoundedStream(r.stream, request.url.host, enc)
        return r


def new_client():
    # identity: no compressed bodies, so the first chunk is never held back by a decoder.
    # keepalive_expiry above the longest min_interval, or paced vendors reconnect every call
    # and "warm" calls are really cold ones.
    return httpx.Client(timeout=httpx.Timeout(120.0, connect=15.0),
                        transport=BoundedTransport(limits=httpx.Limits(keepalive_expiry=60.0)),
                        headers={"Accept-Encoding": "identity"})
