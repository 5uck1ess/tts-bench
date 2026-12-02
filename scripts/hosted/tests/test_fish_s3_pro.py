from scripts.hosted.catalog import CATALOG, MODEL_ID, label
from scripts.hosted.providers import ADAPTERS
from scripts.hosted.providers.batch_a import FishS3Pro
from scripts.hosted.providers.clone import MIN_REC


def test_fish_s3_pro_registered_everywhere():
    assert "fish_s3_pro" in ADAPTERS
    assert ADAPTERS["fish_s3_pro"] is FishS3Pro
    assert CATALOG["fish_s3_pro"][0] == "Fish Audio S3 Pro"
    assert MODEL_ID["fish_s3_pro"] == "s3-pro"
    assert label("fish_s3_pro") == "Fish Audio S3 Pro · s3-pro"
    assert MIN_REC["fish_s3_pro"] == ("—", "10–30")


def test_fish_s3_pro_request_and_cloning():
    ad = FishS3Pro("test-key")
    assert ad.langs == {"en", "fr", "es"}
    assert ad.streaming is True
    assert ad.fmt == "pcm16"
    assert ad.sr == 44100
    assert ad.clone_kind == "voice_id"
    assert ad.clone_cut == "30"

    voice = ad.voice("en")
    assert voice == "bf322df2096a46f18c579d0baa36f41d"
    assert ad.voice("fr") == voice
    assert ad.voice("es") == voice

    req = ad.request("hello", "en", voice)
    assert req["method"] == "POST"
    assert req["url"] == "https://api.fish.audio/v1/tts"
    assert req["headers"] == {"Authorization": "Bearer test-key", "model": "s3-pro"}
    assert req["json"] == {
        "text": "hello",
        "reference_id": voice,
        "format": "pcm",
        "sample_rate": 44100,
        "latency": "balanced",
    }
