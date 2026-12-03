import base64
import io
import json
import wave

import pytest

from scripts.hosted import core, keys
from scripts.hosted.catalog import CATALOG, MODEL_ID, label
from scripts.hosted.page import TRANSPORT_NOTE
from scripts.hosted.providers import ADAPTERS
from scripts.hosted.providers import ws as ws_mod
from scripts.hosted.providers.boson import BosonHiggs31
from scripts.hosted.providers.clone import MIN_REC, NAME, WAV
from scripts.hosted.providers.ws import BosonHiggs31WS
from scripts.hosted.speed_sample import BOTH


def test_boson_higgs31_registered_everywhere():
    assert ADAPTERS["boson_higgs31"] is BosonHiggs31
    assert CATALOG["boson_higgs31"] == ("Boson AI Higgs TTS 3.1", "$14", "")
    assert MODEL_ID["boson_higgs31"] == "higgs-tts-3.1"
    assert label("boson_higgs31") == "Boson AI Higgs TTS 3.1 · higgs-tts-3.1"
    assert MIN_REC["boson_higgs31"] == ("3", "5–30")
    assert BOTH["boson_higgs31"] == (BosonHiggs31, BosonHiggs31WS)
    assert "boson_higgs31" in TRANSPORT_NOTE
    assert keys.FIELD["boson"] == "higgs"


def test_boson_higgs31_request_and_cloning():
    ad = BosonHiggs31("test-key-1234")
    assert ad.langs == {"en", "fr", "es"}
    assert ad.streaming is True
    assert ad.fmt == "pcm16"
    assert ad.sr == 24000
    assert ad.clone_kind == "voice_id"
    assert ad.clone_cut == "30"

    for lang, iso3 in (("en", "eng"), ("fr", "fra"), ("es", "spa")):
        voice = ad.voice(lang)
        assert voice == "louise"
        req = ad.request("hello", lang, voice)
        assert req == {
            "method": "POST",
            "url": "https://api.boson.ai/v1/audio/speech",
            "headers": {"Authorization": "Bearer test-key-1234"},
            "json": {
                "model": "higgs-tts-3.1",
                "input": "hello",
                "voice": "louise",
                "language": iso3,
                "response_format": "pcm",
                "stream": True,
            },
        }

    calls = []

    class _Resp:
        status_code = 200

        def json(self):
            return {"voice_id": "voice_abc123"}

    class _Client:
        def post(self, url, *, headers, data, files):
            calls.append((url, headers, data, files))
            return _Resp()

    vid = ad.create_clone(_Client(), {"wav": b"RIFFDATA", "text": "ref transcript"})
    assert vid == "voice_abc123"
    assert calls == [(
        "https://api.boson.ai/v1/audio/voices",
        {"Authorization": "Bearer test-key-1234"},
        {"ref_text": "ref transcript", "title": NAME},
        {"ref_audio": (WAV, b"RIFFDATA", "audio/wav")},
    )]


def test_boson_higgs31_ws(monkeypatch):
    class _FakeWS:
        def __init__(self, incoming, fail_send=False):
            self.incoming = list(incoming)
            self.fail_send = fail_send
            self.sent = []
            self.closed = False

        def send(self, msg):
            if self.fail_send:
                raise OSError("send failed")
            self.sent.append(json.loads(msg))

        def recv(self, timeout=60):
            return self.incoming.pop(0)

        def close(self):
            self.closed = True

    pcm1 = b"\x01\x00\x02\x00"
    pcm2 = b"\x03\x00"
    fake = _FakeWS([
        json.dumps({"type": "audio", "data": base64.b64encode(pcm1).decode()}),
        b"ignored-binary-frame",
        json.dumps({"type": "audio", "data": base64.b64encode(pcm2).decode()}),
        json.dumps({"type": "flushed"}),
    ])
    seen_connect = []

    def _connect(url, *, additional_headers, max_size):
        seen_connect.append((url, additional_headers, max_size))
        return fake

    monkeypatch.setattr(ws_mod, "connect", _connect)
    ad = BosonHiggs31WS("test-key-1234")
    ws = ad.ws_open("fr")
    assert seen_connect[0][:2] == (
        "wss://api.boson.ai/v1/audio/speech/live",
        {"Authorization": "Bearer test-key-1234"},
    )
    assert fake.sent == [{
        "type": "start",
        "request": {
            "model": "higgs-tts-3.1",
            "voice": "louise",
            "language": "fra",
            "response_format": "pcm",
        },
    }]

    ad.ws_send(ws, "bonjour", "fr", "louise")
    assert fake.sent[1:] == [
        {"type": "text", "text": "bonjour"},
        {"type": "flush"},
    ]
    assert list(ad.ws_recv(ws)) == [pcm1, pcm2]

    err_ws = _FakeWS([json.dumps({"type": "error", "code": "bad_req", "message": "oops"})])
    with pytest.raises(RuntimeError, match="boson_higgs31: bad_req: oops"):
        list(ad.ws_recv(err_ws))

    bad_ws = _FakeWS([], fail_send=True)
    monkeypatch.setattr(ws_mod, "connect", lambda *a, **kw: bad_ws)
    with pytest.raises(OSError, match="send failed"):
        ad.ws_open("en")
    assert bad_ws.closed is True


def _wav_bytes(seconds=4.0, sr=16000):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(b"\0\0" * int(seconds * sr))
    return buf.getvalue()


@pytest.mark.parametrize("bad_vid", ["louise", "voice_", "", None, 123])
def test_boson_clone_rejects_preset_or_invalid_voice_id(tmp_path, monkeypatch, bad_vid):
    ref_dir = tmp_path / "reference"
    ref_dir.mkdir()
    (ref_dir / "tym_hosted_30.wav").write_bytes(_wav_bytes())
    (ref_dir / "tym_hosted_30.txt").write_text("hello", encoding="utf-8")
    clones = tmp_path / "clones.json"
    monkeypatch.setattr(core, "REF_DIR", ref_dir)
    monkeypatch.setattr(core, "CLONES", clones)

    class _Resp:
        status_code = 200

        def json(self):
            return {} if bad_vid is None else {"voice_id": bad_vid}

    class _Client:
        def post(self, *a, **kw):
            return _Resp()

    ad = BosonHiggs31("test-key-1234")
    with pytest.raises(RuntimeError, match="expected custom voice_id"):
        core.prepare_clone(_Client(), ad)
    assert not clones.exists()


def test_boson_clone_error_redacts_key_and_keeps_status(tmp_path, monkeypatch):
    ref_dir = tmp_path / "reference"
    ref_dir.mkdir()
    (ref_dir / "tym_hosted_30.wav").write_bytes(_wav_bytes())
    (ref_dir / "tym_hosted_30.txt").write_text("hello", encoding="utf-8")
    monkeypatch.setattr(core, "REF_DIR", ref_dir)
    monkeypatch.setattr(core, "CLONES", tmp_path / "clones.json")

    secret = "bai-secret-token-987654321"

    class _Resp:
        status_code = 401
        text = f"Unauthorized; echoed Authorization: Bearer {secret}"

    class _Client:
        def post(self, *a, **kw):
            return _Resp()

    ad = BosonHiggs31(secret)
    with pytest.raises(RuntimeError) as direct_err:
        ad.create_clone(_Client(), {"wav": b"RIFFDATA", "text": "hello"})
    assert "HTTP 401" in str(direct_err.value)
    assert secret not in str(direct_err.value)
    assert "[redacted]" in str(direct_err.value)

    with pytest.raises(RuntimeError) as prep_err:
        core.prepare_clone(_Client(), ad)
    assert "HTTP 401" in str(prep_err.value)
    assert secret not in str(prep_err.value)


def test_boson_riff_prefixed_raw_pcm_preserves_samples_and_ttfa_speech(monkeypatch):
    # Samples 18770, 17990 spell b"RIFF" in little-endian PCM16 and exceed SPEECH_THRESHOLD.
    pcm = b"RIFF" + b"\x00\x20" * 2400
    wav, sr, dur = core.to_wav(pcm, "pcm16", 24000, raw_pcm=BosonHiggs31.raw_pcm)
    assert sr == 24000
    assert wav.endswith(pcm)
    assert abs(dur - len(pcm) / 2 / 24000) < 1e-9

    class _StreamResp:
        status_code = 200
        headers = {"content-type": "audio/pcm"}
        http_version = "HTTP/1.1"

        def iter_bytes(self):
            yield pcm

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class _Client:
        def stream(self, *a, **kw):
            return _StreamResp()

    ad = BosonHiggs31("test-key-1234")
    res = core.synth(_Client(), ad, "hello", "en")
    assert res["data"] == pcm
    assert res["ttfa_speech_ms"] is not None

    with pytest.raises(RuntimeError, match="expected audio/pcm"):
        ad.on_headers({"content-type": "audio/wav"})

    class _FakeWS:
        def __init__(self):
            self.incoming = [
                json.dumps({"type": "audio", "data": base64.b64encode(pcm).decode()}),
                json.dumps({"type": "flushed"}),
            ]

        def send(self, msg):
            pass

        def recv(self, timeout=60):
            return self.incoming.pop(0)

        def close(self):
            pass

    monkeypatch.setattr(ws_mod, "connect", lambda *a, **kw: _FakeWS())
    ws_ad = BosonHiggs31WS("test-key-1234")
    ws_res = core.synth(_Client(), ws_ad, "hello", "en")
    assert ws_res["data"] == pcm
    assert ws_res["ttfa_speech_ms"] is not None


def test_boson_ws_aborts_when_cumulative_raw_bytes_exceed_ceiling(monkeypatch):
    monkeypatch.setattr(core, "MAX_RAW_BYTES", 1024)
    closed = []

    class _FakeWS:
        def __init__(self):
            pad = "x" * 600
            self.incoming = [
                json.dumps({"type": "unknown", "pad": pad}),
                json.dumps({"type": "unknown", "pad": pad}),
                json.dumps({"type": "audio", "data": base64.b64encode(b"\x00\x20").decode()}),
                json.dumps({"type": "flushed"}),
            ]

        def send(self, msg):
            pass

        def recv(self, timeout=60):
            return self.incoming.pop(0)

        def close(self):
            closed.append(True)

    monkeypatch.setattr(ws_mod, "connect", lambda *a, **kw: _FakeWS())
    ad = BosonHiggs31WS("test-key-1234")
    with pytest.raises(RuntimeError, match="aborted"):
        ad.synth_ws("hello", "en")
    assert closed == [True]
    assert "en" not in ad._socks
