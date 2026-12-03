import base64
import json

import pytest

from scripts.hosted import keys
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
