import io
import json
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


def test_spero_v1_on_headers_accepts_24khz_mono_and_matching_identity():
    ad = SperoV1("sp_live_testkey123456")
    ad.on_headers(
        {
            "Content-Type": "audio/pcm;rate=24000;channels=1",
            "X-Model": "spero-v1",
            "X-Voice": "spero-f1",
        }
    )
    assert ad.sr == 24000

    ad.on_headers({"content-type": 'audio/pcm; rate="24000"; channels="1"'})
    assert ad.sr == 24000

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
        "audio/pcm;rate=1",
        "audio/pcm;rate=0",
        "audio/pcm;rate=8000",
        "audio/pcm;rate=16000",
        "audio/pcm;rate=48000",
        "audio/pcm;rate=abc",
        "audio/pcm;rate=24000;channels=2",
    ],
)
def test_spero_v1_on_headers_rejects_bad_content_type_or_params(content_type):
    ad = SperoV1("sp_live_testkey123456")
    headers = {"content-type": content_type} if content_type else {}
    with pytest.raises(RuntimeError):
        ad.on_headers(headers)


@pytest.mark.parametrize(
    "bad_headers",
    [
        {"content-type": "audio/pcm;rate=24000;channels=1", "x-model": "spero-other"},
        {"content-type": "audio/pcm;rate=24000;channels=1", "X-Model": ""},
        {"content-type": "audio/pcm;rate=24000;channels=1", "x-voice": "spero-m1"},
        {"content-type": "audio/pcm;rate=24000;channels=1", "X-Voice": ""},
    ],
)
def test_spero_v1_on_headers_rejects_identity_mismatch(bad_headers):
    ad = SperoV1("sp_live_testkey123456")
    with pytest.raises(RuntimeError):
        ad.on_headers(bad_headers)


class _Resp:
    def __init__(self, *, status_code=200, headers=None, chunks=()):
        self.status_code = status_code
        self.headers = headers or {}
        self.http_version = "HTTP/1.1"
        self._chunks = chunks

    def iter_bytes(self):
        yield from self._chunks() if callable(self._chunks) else self._chunks

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _Client:
    def __init__(self, resp):
        self._resp = resp

    def stream(self, *a, **k):
        return self._resp


def _wav24k():
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(b"\x00\x05" * 1200)
    return buf.getvalue()


_W64 = bytes.fromhex("726966662e91cf11a5d628db04c10000")


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param(_wav24k(), id="wav"),
        pytest.param(b"RIFX\x00\x00\x0f\xa0WAVE" + b"\x00" * 200, id="rifx"),
        pytest.param(b"RF64\xff\xff\xff\xffWAVE" + b"\x00" * 200, id="rf64"),
        pytest.param(b"BW64\xff\xff\xff\xffWAVE" + b"\x00" * 200, id="bw64"),
        pytest.param(_W64 + b"\x00" * 8 + b"wave" + b"\x00" * 200, id="wave64"),
        pytest.param(b"FORM\x00\x00\x0f\xa0AIFF" + b"\x00" * 200, id="aiff"),
        pytest.param(b"OggS\x00\x02" + b"\x00" * 200, id="ogg"),
        pytest.param(b"fLaC\x80\x00\x00\x22" + b"\x00" * 200, id="flac"),
        pytest.param(b"ID3\x04\x00\x00\x00\x00\x02\x01" + b"\x00" * 200, id="id3"),
    ],
)
def test_spero_v1_rejects_containers_labeled_audio_pcm(payload):
    ad = SperoV1("sp_live_testkey123456")
    headers = {"content-type": "audio/pcm;rate=24000;channels=1"}
    with pytest.raises(RuntimeError, match="container"):
        core.synth(_Client(_Resp(headers=headers, chunks=[payload[:44], payload[44:]])), ad, "Hi", "en")

    # Also catch containers delivered in 1-byte chunks before synth completes.
    one_byte_chunks = [payload[i : i + 1] for i in range(min(len(payload), 64))]
    with pytest.raises(RuntimeError, match="container"):
        core.synth(_Client(_Resp(headers=headers, chunks=one_byte_chunks)), ad, "Hi", "en")


def test_spero_v1_preserves_small_first_chunk_arrival_timing(monkeypatch):
    clock = {"t": 0.0}
    monkeypatch.setattr(core.time, "perf_counter", lambda: clock["t"])

    first = b"\x00\x20" * 4  # 8 bytes = 4 audible PCM16 samples (> -40 dBFS)
    rest = b"\x00\x20" * 1200

    def timed_chunks():
        clock["t"] = 0.120
        yield first
        clock["t"] = 0.470
        yield rest

    class _TimedClient:
        def stream(self, *a, **k):
            clock["t"] = 0.115
            return _Resp(
                headers={"content-type": "audio/pcm;rate=24000;channels=1"},
                chunks=timed_chunks,
            )

    ad = SperoV1("sp_live_testkey123456")
    res = core.synth(_TimedClient(), ad, "Hello.", "en")
    assert res["data"] == first + rest
    assert res["ttfa_ms"] == 120.0
    assert res["ttfa_speech_ms"] == 120.0


@pytest.mark.parametrize(
    "mp3_bytes",
    [
        # MPEG-1 Layer III, 128 kbps, 44.1 kHz (417-byte frames)
        pytest.param((b"\xff\xfb\x90\x64" + b"\x00" * 413) * 40, id="mpeg1_l3"),
        # MPEG-2 Layer III, 64 kbps, 24 kHz (192-byte frames)
        pytest.param((b"\xff\xf3\x84\x64" + b"\x00" * 188) * 40, id="mpeg2_l3"),
        # Free-format MPEG-1 Layer III, 44.1 kHz
        pytest.param((b"\xff\xfb\x00\x64" + b"\x11" * 496) * 12, id="mpeg_free"),
    ],
)
def test_spero_v1_rejects_tagless_mp3_labeled_audio_pcm(tmp_path, monkeypatch, mp3_bytes):
    monkeypatch.setattr(core, "OUT", tmp_path / "hosted")
    monkeypatch.setattr(core, "PRIVATE", tmp_path / "hosted" / "_private")
    ad = SperoV1("sp_live_testkey123456")
    chunks = [mp3_bytes[i : i + 1024] for i in range(0, len(mp3_bytes), 1024)]
    client = _Client(
        _Resp(
            headers={
                "content-type": "audio/pcm;rate=24000;channels=1",
                "x-model": "spero-v1",
                "x-voice": "spero-f1",
            },
            chunks=chunks,
        )
    )
    res = core.run_cell(client, ad, "default", 1, "en", "Hello.", 1)
    assert res["status"] == "error"
    assert "container" in res["error"]
    assert not (tmp_path / "hosted" / "spero_v1" / "default" / "p1_t1.wav").exists()


def test_spero_v1_keeps_single_mpeg_sync_header_in_pcm(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "OUT", tmp_path / "hosted")
    monkeypatch.setattr(core, "PRIVATE", tmp_path / "hosted" / "_private")
    pcm = (b"\xff\xfb\x90\x64" + b"\x00" * 412) + b"\x05\x00" * 1200
    ad = SperoV1("sp_live_testkey123456")
    client = _Client(
        _Resp(
            headers={"content-type": "audio/pcm;rate=24000;channels=1"},
            chunks=[pcm[:8], pcm[8:]],
        )
    )
    res = core.run_cell(client, ad, "default", 1, "en", "Hello.", 1)
    assert res["status"] == "ok"
    assert (tmp_path / "hosted" / "spero_v1" / "default" / "p1_t1.wav").exists()


def test_spero_v1_preserves_riff_prefixed_raw_pcm_and_rejects_mislabeled_wav():
    # Raw PCM16 starting with b"RIFF" (samples 18770, 17990, no "WAVE") must survive untouched.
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
    with pytest.raises(RuntimeError, match="expected audio/pcm"):
        core.synth(
            _Client(
                _Resp(
                    headers={"content-type": "application/octet-stream"},
                    chunks=[_wav24k()],
                )
            ),
            ad,
            "Hello.",
            "en",
        )


def test_spero_v1_scrubs_key_from_echo_and_sidecar(tmp_path, monkeypatch):
    key = "sp_live_secret_0123456789abcdef"
    ad = SperoV1(key)
    echoed = ad.echo(
        {
            "X-Model": "spero-v1",
            "X-Voice": "spero-f1",
            "X-Request-Id": f"req_{key}",
            "X-Disclosure": f"Bearer {key}",
        },
        None,
    )
    assert key not in json.dumps(echoed)
    assert echoed["X-Disclosure"] == "Bearer [redacted]"
    assert echoed["X-Request-Id"] == "req_[redacted]"

    monkeypatch.setattr(core, "OUT", tmp_path / "hosted")
    monkeypatch.setattr(core, "PRIVATE", tmp_path / "hosted" / "_private")
    pcm = b"\x00\x05" * 1200
    client = _Client(
        _Resp(
            headers={
                "content-type": "audio/pcm;rate=24000;channels=1",
                "x-model": "spero-v1",
                "x-voice": "spero-f1",
                "x-disclosure": f"echo {key}",
            },
            chunks=[pcm],
        )
    )
    res = core.run_cell(client, ad, "default", 1, "en", "Hello.", 1)
    assert res["status"] == "ok"
    sidecar = (tmp_path / "hosted" / "spero_v1" / "default" / "p1_t1.json").read_text(
        encoding="utf-8"
    )
    assert key not in sidecar
    assert "[redacted]" in sidecar


def test_spero_v1_run_cell_errors_on_identity_mismatch_without_writing_wav(tmp_path, monkeypatch):
    key = "sp_live_secret_0123456789abcdef"
    ad = SperoV1(key)
    monkeypatch.setattr(core, "OUT", tmp_path / "hosted")
    monkeypatch.setattr(core, "PRIVATE", tmp_path / "hosted" / "_private")
    pcm = b"\x00\x05" * 1200
    client = _Client(
        _Resp(
            headers={
                "content-type": "audio/pcm;rate=24000;channels=1",
                "x-model": f"spero-other-{key}",
                "x-voice": "spero-m1",
            },
            chunks=[pcm],
        )
    )
    res = core.run_cell(client, ad, "default", 1, "en", "Hello.", 1)
    assert res["status"] == "error"
    assert key not in res["error"]
    assert not (tmp_path / "hosted" / "spero_v1" / "default" / "p1_t1.wav").exists()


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
