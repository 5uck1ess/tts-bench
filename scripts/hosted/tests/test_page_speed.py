import re

from scripts.hosted import page
from scripts.hosted.providers import ADAPTERS
from scripts.hosted.providers.batch_a import FishDrama3, FishS3Pro
from scripts.hosted.providers.batch_c import MiniMaxSpeech28HD
from scripts.hosted.providers.phonic import PhonicMerritt
from scripts.hosted.speed_sample import SKIP, transport


def _row(slug, cls, med, n, days, *, p90=None, err=0, sweep=False, p3=None):
    sp = {"med": med, "p90": p90, "n": n, "err": err, "days": days}
    if sweep:
        sp["sweep"] = True
    return {
        "slug": slug,
        "cls": cls,
        "name": page.CATALOG[slug][0],
        "price": page.CATALOG[slug][1],
        "pnote": page.CATALOG[slug][2],
        "tr": transport(cls),
        "sp": sp,
        "p3": p3,
        "sr": cls.sr,
        "um": 4.2,
        "we": 0.03,
        "flags": [],
    }


def test_speed_counts_days_only_from_valid_warm_speech_samples():
    samples = [
        {"slug": "fish_s3_pro", "transport": "http", "ts": f"2026-12-02T10:0{i}:00+00:00",
         "call": 1, "cold": False, "error": None, "ttfa_speech_ms": 175.0}
        for i in range(10)
    ] + [
        # Error, cold, warmup (call=0), and null-onset rows on two other days must not qualify days.
        {"slug": "fish_s3_pro", "transport": "http", "ts": "2026-12-03T10:00:00+00:00",
         "call": 1, "cold": False, "error": "timeout", "ttfa_speech_ms": 150.0},
        {"slug": "fish_s3_pro", "transport": "http", "ts": "2026-12-03T10:01:00+00:00",
         "call": 1, "cold": True, "error": None, "ttfa_speech_ms": 150.0},
        {"slug": "fish_s3_pro", "transport": "http", "ts": "2026-12-04T10:00:00+00:00",
         "call": 0, "cold": False, "error": None, "ttfa_speech_ms": 150.0},
        {"slug": "fish_s3_pro", "transport": "http", "ts": "2026-12-04T10:01:00+00:00",
         "call": 1, "cold": False, "error": None, "ttfa_speech_ms": None},
    ]
    sp = page._speed(samples, "fish_s3_pro", "http")
    assert sp["n"] == 10
    assert sp["days"] == 1
    assert sp["err"] == 1
    assert page._speed_qualified(FishS3Pro, sp) is False


def test_speed_qualified_boundaries():
    assert page._speed_qualified(FishS3Pro, {"med": 170.0, "n": 9, "days": 3}) is False
    assert page._speed_qualified(FishS3Pro, {"med": 170.0, "n": 10, "days": 2}) is False
    assert page._speed_qualified(
        FishS3Pro, {"med": 170.0, "n": 10, "days": 3, "sweep": True}
    ) is False
    assert page._speed_qualified(PhonicMerritt, {"med": 170.0, "n": 10, "days": 3}) is False
    assert page._speed_qualified(FishS3Pro, {"med": 170.0, "n": 10, "days": 3}) is True


def test_main_table_keeps_provisional_speed_visible_but_unranked():
    rows = [
        _row("fish_drama3", FishDrama3, 204.55, 36, 4, p90=471.15),
        _row("fish_s3_pro", FishS3Pro, 178.2, 3, 1, p90=226.36),
        _row("cartesia_sonic36", ADAPTERS["cartesia_sonic36"], 150.0, 6, 0, sweep=True),
        _row("minimax_speech28hd", MiniMaxSpeech28HD, None, 0, 4),
        _row("phonic_merritt", PhonicMerritt, None, 0, 1, p3=4.5),
    ]
    html = page._main_table(rows)
    tbody = html.split("<tbody>", 1)[1].split("</tbody>", 1)[0]
    trs = re.findall(r"<tr>.*?</tr>", tbody)
    assert len(trs) == 5

    qualified_tr, provisional_tr, sweep_tr, unmeasured_tr, nostream_tr = trs

    assert 'data-metric="ttfa" data-sort="204.5500"' in qualified_tr
    assert ">205</td>" in qualified_tr
    assert "†" not in qualified_tr

    assert 'class="num muted" data-metric="ttfa" data-sort=""' in provisional_tr
    assert ">178 " in provisional_tr
    assert "†</span>" in provisional_tr

    assert 'class="num muted" data-metric="ttfa" data-sort=""' in sweep_tr
    assert ">150 " in sweep_tr
    assert "†</span>" in sweep_tr

    assert 'class="num muted" data-metric="ttfa" data-sort=""' in unmeasured_tr
    assert ">—</td>" in unmeasured_tr
    assert "†" not in unmeasured_tr

    assert 'class="num muted" data-metric="ttfa" data-sort=""' in nostream_tr
    assert ">— " in nostream_tr
    assert "‡</span>" in nostream_tr


def test_detail_grid_lists_qualified_before_provisional_and_non_streaming():
    rows = [
        _row("phonic_merritt", PhonicMerritt, None, 0, 1, p3=4.5),
        _row("fish_s3_pro", FishS3Pro, 178.2, 3, 1, p90=226.36, p3=2.9),
        _row("fish_drama3", FishDrama3, 204.55, 36, 4, p90=471.15, p3=5.1),
    ]
    html = page._detail_grid(rows)
    names = re.findall(r'<div class="name">([^<]+)</div>', html)
    assert names == ["Fish Audio Drama 3", "Fish Audio S3 Pro", "Phonic Merritt"]
    assert "205</div>" in html
    assert "178 †</div>" in html
    assert "— ‡</div>" in html


def test_single_pass_fixture_stays_provisional_until_multiday_samples_accumulate():
    first_pass = [
        {"slug": "fish_s3_pro", "transport": "http", "ts": f"2026-12-02T20:32:1{i}+00:00",
         "call": i, "cold": False, "error": None, "ttfa_speech_ms": ms}
        for i, ms in enumerate((170.7, 208.3, 178.2), start=1)
    ]
    sp1 = page._speed(first_pass, "fish_s3_pro", "http")
    assert sp1["n"] == 3
    assert sp1["days"] == 1
    assert page._speed_qualified(FishS3Pro, sp1) is False

    later_passes = [
        {"slug": "fish_s3_pro", "transport": "http", "ts": f"{day}T{hr}:00:0{i}+00:00",
         "call": i, "cold": False, "error": None, "ttfa_speech_ms": 180.0 + i}
        for day, hours in (("2026-12-03", ("08", "16")), ("2026-12-04", ("08",)))
        for hr in hours
        for i in (1, 2, 3)
    ]
    sp_multi = page._speed(first_pass + later_passes, "fish_s3_pro", "http")
    assert sp_multi["n"] == 12
    assert sp_multi["days"] == 3
    assert page._speed_qualified(FishS3Pro, sp_multi) is True


def test_committed_samples_preserve_existing_qualified_board():
    samples = page._samples()
    drama_sp = page._speed(samples, "fish_drama3", transport(FishDrama3))
    assert page._speed_qualified(FishDrama3, drama_sp) is True

    qualified = [
        slug for slug, cls in ADAPTERS.items()
        if slug not in SKIP and page._speed_qualified(cls, page._speed(samples, slug, transport(cls)))
    ]
    assert "fish_drama3" in qualified
    assert len(qualified) >= 27


def test_hosted_links_to_listen_and_stages_only_public_audio(tmp_path, monkeypatch):
    from scripts.hosted import core

    source, dest = tmp_path / "source", tmp_path / "site"
    dest.mkdir()
    slug = "eleven_v4"
    monkeypatch.setattr(page, "OUT", source)
    monkeypatch.setattr(core, "REF_DIR", source)
    monkeypatch.setattr(page, "_clone_slugs", lambda: {slug: {"seconds": 30}})
    monkeypatch.setattr(page, "_samples", lambda: [])
    monkeypatch.setattr(page, "_scores", lambda: {"default": {}, "cloning": {}})
    for mode in ("default", "cloning"):
        folder = source / slug / mode
        folder.mkdir(parents=True)
        for take in (1, 2, 3):
            (folder / f"p1_t{take}.wav").write_bytes(b"sample")
        (folder / "p1_t1.json").write_text("{}")
    (source / "tym_hosted_full.wav").write_bytes(b"reference")
    page.build(dest, "", "")
    html = (dest / "hosted.html").read_text(encoding="utf-8")
    assert "<audio" not in html and "hgrid listen" not in html
    assert 'href="listen.html#hosted"' in html
    assert 'href="listen.html#m-api-eleven_v4"' in html
    assert 'href="listen.html#clone-api-eleven_v4"' in html
    assert html.count('href="listen.html#m-api-') == 1
    assert len(list(dest.rglob("*.wav"))) == 7
    assert (dest / "hosted/_reference.wav").read_bytes() == b"reference"
    assert not list(dest.rglob("*.json"))
