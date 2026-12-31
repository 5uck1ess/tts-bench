"""Offline checks for the local Speed, Listen and Scores boards."""
import json

import pytest

import publish
import report


def _run(root, name, versions=None):
    run = root / name
    run.mkdir()
    (run / "results.csv").write_text(
        "prompt_id,model,device,run_index,is_cold,ok,ttfa_ms,audio_s,gen_s\n"
        "1,pocket,cpu,0,True,True,60,8,2\n"
        "1,pocket,cpu,1,False,True,44,8,1\n", encoding="utf-8")
    (run / "pocket_cpu_p1.wav").write_bytes(b"original audio")
    if versions:
        (run / "meta.json").write_text(json.dumps({"model_versions": {"pocket": versions}}))
    return run


def test_speed_chart_and_audio_follow_different_versions(tmp_path, monkeypatch):
    monkeypatch.setattr(publish, "WORKTREE", tmp_path)
    for mode in ("default", "cloning"):
        for rig, speed, audio in (("mac", "2.1.0", "2.1.0"), ("linux", "4.0.0", "3.1.0"),
                                  ("windows", "4.0.0", "4.0.0")):
            run = _run(tmp_path, f"{rig}-{mode}", {"speed": speed, "audio": audio})
            report.build_report(run)
            page = (run / "speed.html").read_text(encoding="utf-8")
            assert f"<strong>Pocket-TTS v{speed}</strong>" in page
            assert f'data-name="Pocket-TTS v{speed} · cpu">Pocket-TTS v{speed}<' in page
            assert f'>Pocket-TTS v{audio}<' in (run / "samples.html").read_text(encoding="utf-8")
    publish.build_speed_hub()
    hub = (tmp_path / "speed.html").read_text(encoding="utf-8")
    assert hub.count('data-name="Pocket-TTS v2.1.0 · cpu"') == 2
    assert hub.count('data-name="Pocket-TTS v4.0.0 · cpu"') == 4
    assert hub.count(">8.00×</td>") == 6
    assert "v3.1.0" not in hub

    # If Windows no longer supplies this prompt, both boards must follow Linux audio.
    (tmp_path / "windows-default" / "pocket_cpu_p1.wav").unlink()
    publish.build_listen()
    listen = (tmp_path / "listen.html").read_text(encoding="utf-8")
    assert "Pocket-TTS v3.1.0" in listen and "Pocket-TTS v4.0.0" in listen
    assert "Pocket-TTS (mixed sources)" in listen
    table = publish._scores_table({"pocket"}, publish.LISTEN_DEFAULT_DIRS, {},
                                  [("naq", "NAQ", True)])
    assert "Pocket-TTS v3.1.0" in table


def test_history_matches_only_original_artifacts(tmp_path, monkeypatch):
    run = _run(tmp_path, "mac-default")
    rows = report._read_csv(run / "results.csv")
    speed = report._pocket_fingerprint(run, "speed", rows)
    audio = report._pocket_fingerprint(run, "audio")
    monkeypatch.setitem(report._POCKET_HISTORY, run.name, ((speed, "2.1.0"), (audio, "2.1.0")))
    assert report._run_model_name("pocket", run, None, "speed", rows[::-1]) == "Pocket-TTS v2.1.0"
    meta = {"model_versions": {"pocket": {"speed": "4.0.1"}}}
    assert report._run_model_name("pocket", run, meta, "speed", rows) == "Pocket-TTS v4.0.1"
    assert report._run_model_name("pocket", run, meta, "audio") == "Pocket-TTS v2.1.0"
    meta["model_versions"]["pocket"]["speed"] = None
    assert report._run_model_name("pocket", run, meta, "speed", rows) == "Pocket-TTS"
    rows[1]["gen_s"] = 2.0
    assert report._run_model_name("pocket", run, None, "speed", rows) == "Pocket-TTS"
    (run / "pocket_cpu_p1.wav").write_bytes(b"replacement audio")
    assert report._run_model_name("pocket", run, meta, "audio") == "Pocket-TTS"
    assert report._run_model_name("pocket_18m", run, meta, "speed", rows) == "Pocket-TTS 18M"


@pytest.mark.parametrize("values,label", [
    ([], "Pending (0/3)"),
    ([20, 40], "Pending (2/3)"),
    ([20, 40, 0], "20.0"),
])
def test_coverage_uses_selected_english_wavs(tmp_path, monkeypatch, capsys, values, label):
    monkeypatch.setattr(publish, "WORKTREE", tmp_path)
    win, linux = "windows-default", "linux-default"
    for d in (win, linux):
        (tmp_path / d).mkdir()
        (tmp_path / d / "results.csv").write_text(
            "model,device,prompt_id,ok\nkokoro,cpu,1,True\nkokoro,cpu,2,True\n"
            "kokoro,cpu,3,False\nkokoro,cpu,4,True\nkokoro,cpu,5,True\n")
    # No p3 WAV on either rig. p4 falls back to Linux. p5 is French.
    picks = [(win, "kokoro_cuda_p1.wav"), (win, "kokoro_cpu_p2.wav"), (linux, "kokoro_cpu_p4.wav")]
    others = [(win, "kokoro_cpu_p1.wav"), (linux, "kokoro_cuda_p2.wav"), (win, "kokoro_cpu_p5.wav")]
    for d, wav in picks + others:
        (tmp_path / d / wav).write_bytes(b"x")
    look = {key: {"naq": 99} for key in others}
    look.update({key: {"naq": value} for key, value in zip(picks, values)})
    table = publish._scores_table({"kokoro"}, (win, linux), look, [("naq", "NAQ", True)])
    assert f">{label}</td>" in table
    assert "No WAV for prompts 3" in table
    errors = capsys.readouterr().err
    assert "unavailable (no WAV) for prompts 3" in errors
    if len(values) < 3:
        assert 'data-sort="">Pending' in table
        assert "linux-default/kokoro_cpu_p4.wav" in errors
        assert "p5.wav" not in errors
    else:
        assert 'data-sort="20.0000"' in table
        assert "WARNING" not in errors


def test_no_english_wav_is_unavailable_not_pending(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(publish, "WORKTREE", tmp_path)
    run = _run(tmp_path, "mac-default")
    (run / "pocket_cpu_p1.wav").unlink()
    # A leftover filename outside the board's prompt list is not a Listen pick.
    (run / "pocket_cpu_p2.wav").write_bytes(b"stale")
    table = publish._scores_table({"pocket"}, (run.name,), {}, [("naq", "NAQ", True)])
    assert 'data-sort="">Unavailable</td>' in table
    assert "WARNING" not in capsys.readouterr().err


@pytest.mark.parametrize("score", [None, float("nan"), -1, 101])
def test_bad_or_blank_naq_is_pending(tmp_path, monkeypatch, score):
    monkeypatch.setattr(publish, "WORKTREE", tmp_path)
    run = _run(tmp_path, "mac-default")
    look = {(run.name, "pocket_cpu_p1.wav"): {"naq": score, "utmos": 4.2}}
    agg = publish._model_scores("pocket", ["1"], publish.LISTEN_DEFAULT_DIRS, look)
    assert agg["naq"] is None and agg["utmos"] == 4.2
    assert agg["pending"] == ["mac-default/pocket_cpu_p1.wav"]
    assert agg["unavailable"] == ["2", "3", "4"]
