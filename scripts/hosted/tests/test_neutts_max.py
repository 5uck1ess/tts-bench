import base64
import json

import pytest

from scripts.hosted import keys
from scripts.hosted.catalog import CATALOG, MODEL_NOTE, label
from scripts.hosted.page import TRANSPORT_NOTE
from scripts.hosted.providers import ADAPTERS
from scripts.hosted.providers.clone import MIN_REC, NAME, WAV
from scripts.hosted.providers.neuphonic import NeuTTSMax
from scripts.hosted.providers.ws import NeuTTSMaxWS
from scripts.hosted.speed_sample import BOTH

PCM = b"\x01\x02" * 8


def _event(audio=PCM, sr=24000, **data):
    return {"status_code": 200, "data": {"audio": base64.b64encode(audio).decode(),
                                         "sampling_rate": sr, **data}}


def _sse(*events):
    return b"".join(b"event: message\r\ndata: " + json.dumps(e).encode() + b"\r\n\r\n"
                    for e in events)


def test_registered_on_the_socket_everywhere():
    assert ADAPTERS["neutts_max"] is NeuTTSMaxWS
    assert BOTH["neutts_max"] == (NeuTTSMax, NeuTTSMaxWS)
    assert CATALOG["neutts_max"][0] == "Neuphonic NeuTTS-Max"
    assert label("neutts_max") == "Neuphonic NeuTTS-Max · neutts-max · vendor picks"
    assert "neutts_max" in MODEL_NOTE and "neutts_max" in TRANSPORT_NOTE
    assert keys.FIELD["neuphonic"] == "neutts"


def test_http_request_uses_one_voice_per_language():
    ad = NeuTTSMax("k" * 12)
    assert len({ad.voice(x) for x in ("en", "fr", "es")}) == 3
    assert ad.request("Hola", "es", ad.voice("es")) == {
        "method": "POST", "url": "https://api.neuphonic.com/sse/speak/es",
        "headers": {"X-API-KEY": "k" * 12, "Accept": "text/event-stream"},
        "json": {"text": "Hola", "voice_id": ad.VOICES["es"], "sampling_rate": 24000,
                 "encoding": "pcm_linear"}}


def test_sse_audio_survives_arbitrary_chunking():
    body = _sse(_event(), _event(sr="24000"))  # the live API sends the rate as int or string
    chunks = [body[i:i + 7] for i in range(0, len(body), 7)]
    assert b"".join(NeuTTSMax("k").audio_chunks(iter(chunks))) == PCM * 2


@pytest.mark.parametrize("event, msg", [
    ({"status_code": 400, "errors": ["speed must be a number"]}, "speed must be a number"),
    (_event(sr=16000), "asked for 24000 Hz"),
])
def test_bad_events_raise(event, msg):
    with pytest.raises(RuntimeError, match=msg):
        list(NeuTTSMax("k").audio_chunks(iter([_sse(_event(), event)])))


class _WS:
    """Answers <RESET> with its own empty stop message, as the live socket does."""

    def __init__(self):
        self.out, self.sent = [], []

    def send(self, m):
        self.sent.append(m)
        if m == "<RESET>":
            self.out.append({"data": {"audio": "", "stop": True, "context_id": None}})
            return
        ctx = json.loads(m)["context_id"]
        self.out += [{"data": {**_event()["data"], "stop": stop, "context_id": c}}
                     for stop, c in ((False, "stale"), (False, ctx), (True, ctx))]

    def recv(self, timeout=None):
        return json.dumps(self.out.pop(0))

    def close(self):
        pass


def test_socket_skips_reset_reply_and_stale_audio(monkeypatch):
    ws = _WS()
    ad = NeuTTSMaxWS("k")
    monkeypatch.setattr(ad, "ws_open", lambda lang: ws)
    for _ in range(2):  # second call reuses the socket
        assert ad.synth_ws("Hello.", "en")["data"] == PCM * 2
    assert ws.sent[0] == ws.sent[2] == "<RESET>"
    assert json.loads(ws.sent[1])["text"] == "Hello. <STOP>"


def test_one_cloned_voice_per_language():
    calls = []

    class _Resp:
        status_code = 200

        def json(self):
            return {"data": {"message": "ok", "voice_id": f"v-{len(calls)}"}}

    class _Client:
        def post(self, url, **kw):
            calls.append((url, kw))
            return _Resp()

    ad = NeuTTSMaxWS("k")
    assert ad.create_clone(_Client(), {"wav": b"RIFF", "text": "t"}) == {"en": "v-1", "es": "v-2"}
    assert calls == [("https://api.neuphonic.com/voices", {
        "headers": {"X-API-KEY": "k"}, "params": {"voice_name": f"{NAME} {lang}", "lang_code": lang},
        "files": {"voice_file": (WAV, b"RIFF", "audio/wav")}}) for lang in ("en", "es")]
    assert (ad.clone_cut, ad.clone_langs) == ("10", {"en", "es"})
    assert MIN_REC["neutts_max"] == ("3", "3–10")
