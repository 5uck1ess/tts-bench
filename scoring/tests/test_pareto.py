"""Homepage Pareto chart: frontier rules, agreement with the Scores page, page wiring."""
import importlib
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

pareto = importlib.import_module("pareto")
publish = importlib.import_module("publish")
JS = Path(pareto.SCRIPT_PATH)


def _p(id_, naq, wer, src="local"):
    return {"id": id_, "name": id_, "src": src, "naq": naq, "wer": wer}


POINTS = [
    _p("top", 90, 6), _p("mid", 80, 4, "hosted"), _p("mid-twin", 80, 4),
    _p("same-naq-worse-wer", 80, 5), _p("same-wer-worse-naq", 70, 4),
    _p("clean", 10, 1), _p("beaten", 50, 9, "hosted"),
]
FRONT = ["top", "mid", "mid-twin", "clean"]


def test_frontier_keeps_ties_and_drops_dominated():
    assert [p["id"] for p in pareto.frontier(POINTS)] == FRONT
    # Recomputed per source: a hosted point only counts against what is shown.
    hosted = [p for p in POINTS if p["src"] == "hosted"]
    assert [p["id"] for p in pareto.frontier(hosted)] == ["mid"]
    assert pareto.frontier([]) == []


def _node(code, payload):
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    out = subprocess.run([node, "-e", code, str(JS)], input=json.dumps(payload),
                         capture_output=True, text=True, encoding="utf-8", check=True)
    return json.loads(out.stdout)


READ = ("const a=require(process.argv[1]);"
        "const d=JSON.parse(require('fs').readFileSync(0,'utf8'));")


def test_browser_frontier_matches_python():
    got = _node(READ + "console.log(JSON.stringify(a.frontier(d).map(p=>p.id)))", POINTS)
    assert got == FRONT


def test_nearby_frontier_markers_keep_both_centers_visible():
    dots = [{"x": x, "y": y, "r": 10} for x, y in [(0, 10), (4, 2), (80, 1)]]
    radii = _node(READ + "console.log(JSON.stringify(d.map(p=>a.frontierRadius(p,d))))", dots)
    assert min(radii) >= 3.5
    assert radii[0] + 1.25 * radii[1] < (4 ** 2 + 8 ** 2) ** 0.5
    assert radii[2] == 10


def test_labels_do_not_overlap_in_a_crowd():
    items = [{"x": 300 + 12 * i, "y": 300 - 14 * i, "r": 10, "w": 130, "h": 21} for i in range(9)]
    bounds = {"x": 40, "y": 30, "w": 900, "h": 500}
    boxes = _node(READ + "const r=a.placeLabels(d.items,d.items.map(i=>({...i,front:true})),d.bounds,[]);"
                  "console.log(JSON.stringify(r))", {"items": items, "bounds": bounds})
    for i, a in enumerate(boxes):
        assert a["x"] >= 40 and a["y"] >= 30 and a["x"] + a["w"] <= 940 and a["y"] + a["h"] <= 530
        for b in boxes[i + 1:]:
            assert (a["x"] + a["w"] <= b["x"] or b["x"] + b["w"] <= a["x"]
                    or a["y"] + a["h"] <= b["y"] or b["y"] + b["h"] <= a["y"])


def test_render_escapes_names_and_lists_missing():
    html = pareto.render([_p("</script><b>x", 70, 3)], ["No <Score>"])
    assert "</script><b>x" not in html
    assert "No &lt;Score&gt;" in html
    assert "No scored models yet" in pareto.render([])


@pytest.fixture
def site(tmp_path, monkeypatch):
    gh = tmp_path / "pages"
    d = gh / "windows-default"
    d.mkdir(parents=True)
    (d / "results.csv").write_text("model,device,prompt_id,ok\nkokoro,cuda,1,True\n"
                                   "piper,cpu,1,True\n", encoding="utf-8")
    (d / "kokoro_cuda_p1.wav").write_bytes(b"x")
    (d / "piper_cpu_p1.wav").write_bytes(b"x")
    head = "dir,wav,model,mode,prompt_id,utmos,wer,sim,health\n"
    (tmp_path / "scores.csv").write_text(
        head + "windows-default,kokoro_cuda_p1.wav,kokoro,default,1,4.1,0.05,,\n"
        "windows-default,piper_cpu_p1.wav,piper,default,1,4.0,0.04,,\n", encoding="utf-8")
    (tmp_path / "hosted.csv").write_text(
        head + "neutts_max/default,p1_t1.wav,neutts_max,default,1,4.2,0.02,,\n"
        "neutts_max/default,p1_t2.wav,neutts_max,default,1,4.2,0.04,,\n"
        "not_a_vendor/default,p1_t1.wav,not_a_vendor,default,1,4.9,0.00,,\n", encoding="utf-8")
    (tmp_path / "naq.csv").write_text(  # piper is left unscored
        "dir,wav,model,prompt_id,naq\nwindows-default,kokoro_cuda_p1.wav,kokoro,1,71.6\n"
        "neutts_max/default,p1_t1.wav,neutts_max,1,80\n"
        "neutts_max/default,p1_t2.wav,neutts_max,1,84\n", encoding="utf-8")
    monkeypatch.setattr(publish, "WORKTREE", gh)
    monkeypatch.setattr(publish, "SCORES_CSV", tmp_path / "scores.csv")
    monkeypatch.setattr(publish, "HOSTED_SCORES_CSV", tmp_path / "hosted.csv")
    monkeypatch.setattr(publish, "NAQ_SCORES_CSV", tmp_path / "naq.csv")
    return gh


def test_points_are_the_scores_page_values(site):
    points, missing = publish.frontier_points()
    by = {p["id"]: p for p in points}
    assert set(by) == {"local:kokoro", "hosted:neutts_max"} and missing == ["Piper"]
    assert by["hosted:neutts_max"]["naq"] == 82 and by["hosted:neutts_max"]["wer"] == pytest.approx(3)
    assert by["local:kokoro"]["clip"] == "windows-default/kokoro_cuda_p1.wav"
    assert by["hosted:neutts_max"]["clip"] is None  # no dead player when the clip is absent
    publish.build_scores()
    scores = (site / "scores.html").read_text(encoding="utf-8")
    for p in points:
        assert f'data-sort="{p["naq"]:.4f}">{pareto.format_naq(p["naq"])}</td>' in scores
        assert f'data-sort="{p["wer"] / 100:.4f}"' in scores


def test_naq_precision_matches_chart_at_half_tenths():
    # JS (80.25).toFixed(1) is 80.3. Direct Python formatting would round to 80.2.
    assert pareto.format_naq(80.25) == "80.3"
    assert pareto.format_naq(80.24999) == "80.3"
    assert pareto.format_naq(80.2499) == "80.2"
    assert pareto.format_naq(100) == "100.0"


def test_landing_leads_with_the_chart_and_links_every_page(site):
    publish.build_landing()
    html = (site / "index.html").read_text(encoding="utf-8")
    assert html.index('id="pareto"') < html.index('class="home-links"')
    assert "estimates how human the delivery sounds" in html and "typical bench" not in html
    data = json.loads(re.search(r'id="pareto-data">(.*?)</script>', html, re.S).group(1))
    assert len(data["points"]) == 2 and data["focus"] == pareto.FOCUS
    for page in ("listen", "scores", "speed", "hosted", "capabilities", "archive"):
        assert f'href="{page}.html"' in html
    assert "5uck1ess-tts-arena.hf.space" in html and "Not plotted" in html


def test_page_tops_keep_the_ids_the_shared_script_needs():
    top = publish._site_top("scores", "Scores")
    assert 'class="site-logo" href="./"' in top and 'href="./">Overview' in top
    assert 'class="site-github" href="https://github.com/5uck1ess/tts-bench"' in top
    for id_ in ("filter", "reset-sort", "theme-toggle"):
        assert f'id="{id_}"' in top
    assert 'id="filter"' not in publish._site_top("index", "Home", tools=False)


def test_every_page_uses_the_one_stylesheet(site):
    """Colours live in assets/site.css; a page-level palette is how the pages drifted apart."""
    css = (publish.REPO / "assets" / "site.css").read_text(encoding="utf-8")
    known = set(re.findall(r"(--[\w-]+):", css))
    assert set(re.findall(r"var\((--[\w-]+)", css + pareto.STYLE)) <= known
    assert not re.search(r"#[0-9a-fA-F]{3,8}\b(?![^{]*\{)", pareto.STYLE)
    publish.build_top_level()
    pages = list(site.glob("*.html"))
    assert len(pages) >= 6
    for page in pages:
        assert page.read_text(encoding="utf-8").count(css) == 1, page.name


def test_listen_mixes_public_api_takes_with_local_clips(site):
    for rel in ("hosted/neutts_max/default/p1_t2.wav", "hosted/neutts_max/default/p1_t3.wav",
                "hosted/neutts_max/cloning/p2_t1.wav", "hosted/_reference.wav",
                "hosted/not_a_vendor/default/p1_t1.wav"):
        path = site / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
    publish.build_listen()
    html = (site / "listen.html").read_text(encoding="utf-8")
    prompt, model = html.split('<div id="view-by-model"')
    for view in (prompt, model):
        assert 'src="windows-default/kokoro_cuda_p1.wav"' in view
        assert 'src="hosted/neutts_max/default/p1_t2.wav"' in view
        assert 'value="hosted/neutts_max/default/p1_t3.wav">Take 3' in view
        assert "hosted/neutts_max/default/p1_t1.wav" not in view
        assert 'src="hosted/neutts_max/cloning/p2_t1.wav"' in view
        assert 'src="hosted/_reference.wav"' in view
        assert "not_a_vendor" not in view
    assert 'id="m-api-neutts_max"' in model
    point = next(p for p in publish.frontier_points()[0] if p["src"] == "hosted")
    assert point["listen"] == "listen.html#m-api-neutts_max"
    assert point["clip"] == "hosted/neutts_max/default/p1_t2.wav"
