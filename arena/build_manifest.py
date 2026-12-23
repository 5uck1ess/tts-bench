"""LOCAL build tool: scan _gh-pages canonicals (+ hosted/) -> arena/clips_manifest.json.

Replicates naq_lab/vote.py build_inventory selection rules (rig/device priority,
NO_PRESET_VOICE drop, Mac-cloning exclusion, cloning->default fallback) but emits
gh-pages URLs instead of local paths. Run locally after publishing; the committed
manifest is what the Space loads. Imports scoring.prompts (public) — never naq_lab.
"""

import argparse
import glob
import json
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GH = os.path.join(REPO, "_gh-pages")

RIG_PRIO = {"windows": 0, "linux": 1, "mac": 2}
DEV_PRIO = {"cuda": 0, "mps": 1, "cpu": 2}

# Mirrors naq_lab/vote.py NO_PRESET_VOICE and publish.py: zero-shot models whose
# no-reference "default" run is actually a Chris clone -> excluded from default lens.
NO_PRESET_VOICE = {
    "moss_tts", "moss_tts_v15", "moss_tts_nano", "fish_15", "fish_s2", "metavoice",
    "zonos3_small",  # no preset voice; mirrors publish.py
    "drama3",  # no preset voice; mirrors publish.py
    "hojo_80m",  # cloning-only (reference required); mirrors publish.py
    "miratts",  # pure cloner; no-reference run clones house Chris; mirrors publish.py
    "openvoice", "zipvoice", "zonos", "zonos2", "vibevoice_15b", "vibevoice_7b", "echo",
    "breeze_tts2",
    # dots_tts is NOT here: it has a real (if per-prompt varying) default voice and
    # shows on the Default board with a badge. Mirrors publish.py -- keep in sync.
    "cosyvoice",  # pure zero-shot cloning, no model-native preset (mirrors publish.py)
    "miotts_01b", "miotts_06b",  # MioTTS: pure zero-shot cloner, cloning board only
    "wavtts",  # WavTTS: pure zero-shot cloner (ref wav + .txt), cloning board only
    "voxtream3",  # VoXtream3: pure zero-shot cloner (wav only), cloning board only
    # Qwen3-TTS *Base* (both runtimes): reference-only, no model-native preset voice.
    # CustomVoice (qwentts_06b_custom) is the Qwen row with real preset timbres.
    "qwentts", "qwentts_06b", "qwentts_fast",
    # Sopro V2 Turbo has no model-native preset voice; both vocoder engines
    # require a reference wav and belong on the cloning board only.
    "sopro", "sopro_streaming",
    # No model-native preset voice: the no-reference run clones the house Chris
    # reference, so these are reference-only (cloning board). Their fallback was
    # jo.wav until 2026-07-29 -- see docs/known-issues.md.
    "f5tts", "indextts", "indextts25", "step_editx",
    "firered3", "auk_base", "auk_flash",
    # VoxMel: continuation cloner, no preset; the no-reference run clones house Chris.
    "voxmel_06b", "voxmel_03b",
    # Same defect, caught in the follow-up pass: these stored the fallback as a bare
    # stem ("jo") rather than "jo.wav", so the first sweep's grep missed them.
    "neutts_air", "neutts_nano", "luxtts",
}

# Held OUT of the manifest entirely (BOTH lenses) — known-bad output that would
# pollute the live Elo. Add a slug here to hold it; remove once it's fixed/re-OK'd.
#   (empty) — cosyvoice un-held 2026-06-16: long-form output is unstable, but Tym
#   OK'd adding it (cloning lens only — it stays in NO_PRESET_VOICE) so public votes
#   reflect its real, sometimes-bad quality.
HOLD_FROM_POOL = set()

# Held out by (model, prompt_id) rather than whole-model — for a model that renders
# most prompts fine but has one clip that is not a fair thing to vote on. The board
# still carries the row and its real score; only the pairwise pool skips the clip.
#   neutts_nano p6: 0.02 s of silence on any sentence starting with "Este" — both
#   rigs, cpu and cuda. Nothing to vote on; its en/fr clips are fine.
#   (firered3 p1 was held here until 2026-10-20: its 0.96 s "female." clip was our
#   truncated house transcript, not the model. The re-benched clip reads the full
#   prompt at WER 0, so the hold is gone. See docs/known-issues.md.)
HOLD_CLIPS = {("neutts_nano", 6)}

# Mirrors publish.py SPEED_ONLY: models with a speed row but no place in the vote
# pool because their audio duplicates another tracked model (kokoro_mlx == kokoro).
SPEED_ONLY = {
    "kokoro_mlx",
    # qwentts: no publishable clip set -- the stock-runtime decode runs away on the
    # longer prompts, so only the pre-fix jo clone exists (wrong voice). Held out of
    # the vote pool; qwentts_fast is the same checkpoint and stays votable.
    # Mirrors publish.py -- keep in sync. See docs/known-issues.md.
    "qwentts",
    # qwentts_06b (0.6B Base): same runaway, plus truncated audio on the runs that
    # did finish. Never benched into a canonical. Mirrors publish.py.
    "qwentts_06b",
}

_WAV_RE = re.compile(r"(.+)_(cuda|mps|cpu)_p(\d+)\.wav$")


def _base_url() -> str:
    """gh-pages base from the git remote (https://<user>.github.io/<repo>/)."""
    import subprocess
    url = subprocess.check_output(
        ["git", "-C", REPO, "remote", "get-url", "origin"], text=True).strip()
    s = url[len("https://"):] if url.startswith("https://") else url
    s = s[len("git@"):].replace(":", "/") if s.startswith("git@") else s
    parts = s.replace(".git", "").split("/")
    return f"https://{parts[1]}.github.io/{parts[2]}/"


def scan_dirs(gh_root, mode: str, base_url: str):
    """Return ``(clips, reference_url)`` for ``mode``.

    ``clips`` is a list of ``{"model","prompt","url"}`` (best rig/device per
    (model, prompt)). ``reference_url`` is the cloning target wav (or None).
    Pure over the filesystem under ``gh_root`` — no network.
    """
    gh_root = str(gh_root)
    found = {}   # (model, prompt) -> (rank, url)
    # HOLD_FROM_POOL (known-bad, not votable yet) and SPEED_ONLY (audio duplicates
    # another tracked model) are both dropped in every mode.
    drop = (NO_PRESET_VOICE if mode == "default" else set()) | HOLD_FROM_POOL | SPEED_ONLY

    def scan(glob_pat, only=None):
        for d in glob.glob(glob_pat):
            rig = os.path.basename(d).split("-")[0]
            if rig not in RIG_PRIO:
                continue
            if mode == "cloning" and rig == "mac":
                continue
            for w in glob.glob(os.path.join(d, "*.wav")):
                fn = os.path.basename(w)
                m = _WAV_RE.match(fn)
                if not m:
                    continue
                model, dev, p = m.group(1), m.group(2), int(m.group(3))
                if model in drop or (only is not None and model not in only):
                    continue
                if (model, p) in HOLD_CLIPS:
                    continue
                rank = (RIG_PRIO[rig], DEV_PRIO.get(dev, 9))
                key = (model, p)
                url = base_url + os.path.basename(d) + "/" + fn
                if key not in found or rank < found[key][0]:
                    found[key] = (rank, url)

    scan(os.path.join(gh_root, f"*-{mode}"))
    if mode == "cloning":
        missing = NO_PRESET_VOICE - {model for (model, _) in found}
        if missing:
            scan(os.path.join(gh_root, "*-default"), only=missing)

    reference_url = None
    if mode == "cloning":
        for d in sorted(glob.glob(os.path.join(gh_root, "*-cloning")),
                        key=lambda p: RIG_PRIO.get(os.path.basename(p).split("-")[0], 9)):
            cand = os.path.join(d, "_reference.wav")
            if os.path.exists(cand):
                reference_url = base_url + os.path.basename(d) + "/_reference.wav"
                break

    clips = [{"model": m, "prompt": p, "url": url}
             for (m, p), (_, url) in sorted(found.items())]
    return clips, reference_url


# Hosted pools (paid APIs, hosted.html): their own lenses with their own Elo, never paired
# with a local model. Slugs are namespaced so a vendor can never share a name, a ranking row
# or a reveal entry with a local model. Take 1 of each prompt only, so every model offers one
# clip per prompt, as in the local pools.
HOSTED_PREFIX = "hosted:"
HOSTED_MODES = {"hosted-default": "default", "hosted-cloning": "cloning"}
_HOSTED_WAV_RE = re.compile(r"p(\d+)_t1\.wav$")


def scan_hosted(gh_root, lens: str, base_url: str, slugs) -> tuple:
    """Return ``(clips, reference_url)`` for a hosted lens ("default" | "cloning").

    Only ``slugs`` (the board vendors) are read, so a scored test folder never enters the
    pool. ``HOLD_FROM_POOL`` / ``HOLD_CLIPS`` take the namespaced slug, as in the clips."""
    root = os.path.join(str(gh_root), "hosted")
    clips = []
    for slug in sorted(slugs):
        model = HOSTED_PREFIX + slug
        if model in HOLD_FROM_POOL:
            continue
        for w in sorted(glob.glob(os.path.join(root, slug, lens, "p*_t1.wav"))):
            m = _HOSTED_WAV_RE.search(os.path.basename(w))
            if not m or (model, int(m.group(1))) in HOLD_CLIPS:
                continue
            clips.append({"model": model, "prompt": int(m.group(1)),
                          "url": f"{base_url}hosted/{slug}/{lens}/{os.path.basename(w)}"})
    clips.sort(key=lambda c: (c["model"], c["prompt"]))
    ref = None
    if lens == "cloning" and os.path.exists(os.path.join(root, "_reference.wav")):
        ref = base_url + "hosted/_reference.wav"
    return clips, ref


def build_manifest(gh_root, base_url, prompts: dict, model_meta: dict | None = None,
                   hosted: dict | None = None) -> dict:
    """model_meta: {slug: {"name": display, "url": checkpoint_url}} — embedded so
    the Space can reveal model names+links AFTER a vote without importing report.py.
    Only slugs that actually appear in the clips are emitted."""
    modes = {}
    slugs = set()
    for mode in ("default", "cloning"):
        clips, ref = scan_dirs(gh_root, mode, base_url)
        modes[mode] = {"reference_url": ref, "clips": clips}
        slugs.update(c["model"] for c in clips)
    # hosted: {slug: display name} of the board vendors; None/empty = no hosted pools.
    for mode, lens in HOSTED_MODES.items():
        if not hosted:
            break
        clips, ref = scan_hosted(gh_root, lens, base_url, hosted)
        if clips:
            modes[mode] = {"reference_url": ref, "clips": clips}
            slugs.update(c["model"] for c in clips)
    meta = dict(model_meta or {})
    meta.update({HOSTED_PREFIX + s: {"name": n, "url": None} for s, n in (hosted or {}).items()})
    models = {s: meta.get(s, {"name": s, "url": None}) for s in sorted(slugs)}
    return {"base_url": base_url, "prompts": prompts, "modes": modes, "models": models}


def main():
    ap = argparse.ArgumentParser(description="Build arena/clips_manifest.json from _gh-pages.")
    ap.add_argument("--gh-root", default=GH)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "clips_manifest.json"))
    args = ap.parse_args()

    sys.path.insert(0, REPO)
    from scoring.prompts import PROMPT_BY_ID  # {str(pid): (lang, text)} — public
    from report import MODEL_DISPLAY_NAMES, MODEL_URL  # presentation registry — public
    prompts = {pid: [lang, text] for pid, (lang, text) in PROMPT_BY_ID.items()}
    meta = {s: {"name": MODEL_DISPLAY_NAMES.get(s, s), "url": MODEL_URL.get(s)}
            for s in set(MODEL_DISPLAY_NAMES) | set(MODEL_URL)}

    from scripts.hosted.catalog import CATALOG  # board vendors + display names — public
    hosted = {slug: row[0] for slug, row in CATALOG.items()}

    manifest = build_manifest(args.gh_root, _base_url(), prompts, meta, hosted)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    n = {m: len(b["clips"]) for m, b in manifest["modes"].items()}
    print(f"wrote {args.out}  clips={n}  base={manifest['base_url']}")


if __name__ == "__main__":
    main()
