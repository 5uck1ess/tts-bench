import io
import wave

import pytest

from scripts.hosted import core
from scripts.hosted.catalog import CATALOG, MODEL_ID, label
from scripts.hosted.page import NO_CLONE
from scripts.hosted.providers import ADAPTERS
from scripts.hosted.providers.spero import SperoV1
from scripts.hosted.speed_sample import BOTH


def test_spero_v1_registered_everywhere():
    assert ADAPTERS["spero_v1"] is SperoV1
    assert CATALOG["spero_v1"] == ("Spero TTS", "$20", "")
    assert MODEL_ID["spero_v1"] == "spero-v1"
    assert label("spero_v1") == "Spero TTS · spero-v1"
    assert "spero_v1" in NO_CLONE
    assert SperoV1.clone_kind is None
    assert "spero_v1" not in BOTH


def test_spero_v1_request_and_echo():
    ad = SperoV1("sp_live_testkey123456")
    assert ad.langs == {"en"}
    assert ad.streaming is True
    assert ad.fmt == "pcm16"
    assert ad.sr == 24000
    assert ad.raw_pcm is True

    voice = ad.voice("en")
    assert voice == "spero-f1"
    req = ad.request("Hello world.", "en", voice)
    assert req == {
        "method": "POST",
        "url": "https://api.spero.audio/v1/audio/speech",
        "headers": {"Authorization": "Bearer sp_live_testkey123456"},
        "json": {
            "model": "spero-v1",
            "input": "Hello world.",
            "voice": "spero-f1",
            "response_format": "pcm",
            "stream": True,
        },
    }
    assert "speed" not in req["json"]
    assert "sample_rate" not in req["json"]

    echoed = ad.echo(
        {
            "X-Model": "spero-v1",
            "X-Voice": "spero-f1",
            "X-Characters": "12",
            "X-Cost-USD": "0.000240",
            "X-Queue-Wait-Ms": "15",
            "X-Request-Id": "req_123",
            "X-Disclosure": "AI-generated audio",
            "X-Audio-Seconds": "1.2",
            "Authorization": "Bearer secret",
            "X-Data-Retention": "zero",
        },
        None,
    )
    assert echoed == {
        "X-Model": "spero-v1",
        "X-Voice": "spero-f1",
        "X-Characters": "12",
        "X-Cost-USD": "0.000240",
        "X-Queue-Wait-Ms": "15",
        "X-Request-Id": "req_123",
        "X-Disclosure": "AI-generated audio",
        "X-Audio-Seconds": "1.2",
    }


def test_spero_v1_on_headers_accepts_audio_pcm_and_parses_params():
    ad = SperoV1("sp_live_testkey123456")
    ad.on_headers({"Content-Type": "audio/pcm;rate=24000;channels=1"})
    assert ad.sr == 24000

    ad.on_headers({"content-type": 'audio/pcm; rate="16000"; channels="1"'})
    assert ad.sr == 16000

    # Bare audio/pcm resets sr back to the class default (24000), never leaking the prior call.
    ad.on_headers({"content-type": "audio/pcm"})
    assert ad.sr == 24000


@pytest.mark.parametrize(
    "content_type",
    [
        "",
        "audio/wav",
        "audio/mpeg",
        "application/octet-stream",
        "application/json",
        "audio/pcm;rate=0",
        "audio/pcm;rate=abc",
        "audio/pcm;rate=24000;channels=2",
    ],
)
def test_spero_v1_on_headers_rejects_bad_content_type_or_params(content_type):
    ad = SperoV1("sp_live_testkey123456")
    headers = {"content-type": content_type} if content_type else {}
    with pytest.raises(RuntimeError):
        ad.on_headers(headers)


class _Resp:
    def __init__(self, *, status_code=200, headers=None, chunks=()):
        self.status_code = status_code
        self.headers = headers or {}
        self.http_version = "HTTP/1.1"
        self._chunks = list(chunks)

    def iter_bytes(self):
        yield from self._chunks

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _Client:
    def __init__(self, resp):
        self._resp = resp

    def stream(self, *a, **k):
        return self._resp


def test_spero_v1_preserves_riff_prefixed_raw_pcm_and_rejects_mislabeled_wav():
    # Raw PCM16 starting with b"RIFF" (samples 18770, 17990) must survive untouched.
    pcm = b"RIFF" + b"\x00\x05" * 1200
    ad = SperoV1("sp_live_testkey123456")
    res = core.synth(
        _Client(
            _Resp(
                headers={"content-type": "audio/pcm;rate=24000;channels=1"},
                chunks=[pcm[:100], pcm[100:]],
            )
        ),
        ad,
        "Hello.",
        "en",
    )
    assert res["data"] == pcm
    assert res["ttfa_speech_ms"] is not None
    wav, sr, dur = core.to_wav(res["data"], ad.fmt, ad.sr, raw_pcm=ad.raw_pcm)
    assert sr == 24000
    assert wav.endswith(pcm)
    assert abs(dur - len(pcm) / 2 / 24000) < 1e-9

    # Mislabeled application/octet-stream carrying a WAV container must be rejected.
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(b"\x00\x05" * 1200)
    with pytest.raises(RuntimeError, match="expected audio/pcm"):
        core.synth(
            _Client(
                _Resp(
                    headers={"content-type": "application/octet-stream"},
                    chunks=[buf.getvalue()],
                )
            ),
            ad,
            "Hello.",
            "en",
        )


def test_spero_v1_error_scrubs_key():
    key = "sp_live_secret_0123456789abcdef"
    ad = SperoV1(key)
    body = f'{{"error": "bad auth {key}"}}'.encode()
    with pytest.raises(RuntimeError) as exc:
        core.synth(
            _Client(_Resp(status_code=401, headers={"content-type": "application/json"}, chunks=[body])),
            ad,
            "Hello.",
            "en",
        )
    assert key not in str(exc.value)
    assert "[redacted]" in str(exc.value)
