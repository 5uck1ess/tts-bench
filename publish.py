"""Publish a bench run to the gh-pages branch for GitHub Pages hosting.

Copies a chosen results/<date>/ subdir (report.html + wavs + CSV) to a
worktree on the gh-pages branch, rebuilds a top-level index of published
runs, commits, and pushes. After GitHub Pages is enabled in repo settings
(branch: gh-pages, folder: /):

    https://<user>.github.io/<repo>/                       <- index
    https://<user>.github.io/<repo>/<run-name>/report.html <- one run

The master branch is never touched — gh-pages is managed via a separate
git worktree at _gh-pages/.

Usage:
    python publish.py results/2026-05-23_2203          # publish + push
    python publish.py results/2026-05-23_2203 --no-push # commit only
    python publish.py --list                            # list published runs
"""

import argparse
import csv
import json
import shutil
import subprocess
import sys
from functools import cache
from html import escape
from pathlib import Path

# Windows console defaults to cp1252; force UTF-8 so em-dashes / arrows in
# print() messages don't crash mid-run.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from report import (
    STYLE, SCRIPT, PROMPT_INFO, MODEL_SIZE, MODEL_KIND, MODEL_URL,
    MODEL_SR, MODEL_EXPRESSIVE, MODEL_LICENSE, MODEL_LANGS,
    _ds, _is_bench_csv, _read_csv, _read_meta, _rig_summary, _sort_prompt_ids, build_report,
    _build_context, _speed_table_html, _run_model_name, _display_name, _release_label, _release_td, _size_td,
    _is_multilingual, _is_commercial, _sr_hz, _is_crosslingual, MODEL_LANGS,
    HOUSE_REF_LABEL, display_ref, guide, page_top, segmented,
)
import pareto
from harness import MODELS as _HARNESS_MODELS

# Models whose runner advertises a CPU device (harness MODELS tuple, devices at
# index 4) — drives the "runs on CPU" capability flag/filter.
_CPU_OK = frozenset(row[0] for row in _HARNESS_MODELS if "cpu" in row[4])

# Cloning models that ALSO ship selectable preset voices (README: both Predefined
# and Cloning are ✓). Every other model is clone-only or preset-only via MODEL_KIND.
# audio8/audio8_fast/audio8_01b/audio8_realistic: `<|speaker:N|>` selects a real built-in voice on
# both checkpoints (verified on Win-5090), so their no-reference run is a genuine
# default voice, not a Chris-clone fallback — they belong here, NOT in
# NO_PRESET_VOICE. Measured F0 spread across the English prompts backs it: the 0.1B
# holds 2.39 semitones, tighter than the 0.6B's 8.56 (see docs/known-issues.md).
# steertts/steertts_noflow: 2,825 built-in voices (default voice_1361) selected by
# id, so the no-reference run is a genuine preset, not a clone fallback.
# ming: built-in "US_James" IP voice (task="IP", no reference) on the default lens.
# kittentts2: 115 built-in voices (default Bruno, the repo's own default_voice).
# ribt: default = upstream's bundled af_heart ref.wav (the voice it was fine-tuned on).
# zonos3_mini: shipped preset voices, per language (Wyatt / Gaspard / Rodrigo; 27 ship with the weights).
# reverb: 16 shipped preset voices, pinned per language (en_male_narrator_1 / fr_male_standard / es_male_standard_1).
# tontaube: 46 bundled reference voices the server ships (default Marcus.mp3), pinned per language (Marcus / Adam / Fernando).
# pocket_18m / velvet_small: 27 Kyutai preset voices (default anna) + zero-shot cloning.
_PRESET_AND_CLONE = {"outetts", "voxtral", "audio8", "audio8_fast", "audio8_01b",
                     "audio8_realistic", "steertts", "steertts_noflow", "ming", "ming_tiny", "kittentts2",
                     "ribt", "zonos3_mini", "reverb", "tontaube", "pocket_18m", "velvet_small",
                     "neutts_mini"}

# Models that synthesize more than English — derived from report.MODEL_LANGS (the
# single source of truth) so the Listen badge can never disagree with the
# Capabilities page. Used only for the at-a-glance "multilingual" badge.
MODEL_MULTILINGUAL = frozenset(m for m in MODEL_LANGS if _is_multilingual(m))

# Cloning models with NO preset/built-in voice: their no-`--reference` "default"
# run falls back to cloning the bundled reference clip, so the default sample is
# just a (different, non-deterministic take of a) Chris clone — not a real default
# voice. The Listen gallery shows these only under Cloning, never in the
# Default-voice section. (styletts2 → bundled LibriVox speaker, and VibeVoice 0.5B
# → the en-Emma_woman preset, DO have genuine defaults, so they're not here.)
NO_PRESET_VOICE = {
    "moss_tts", "moss_tts_v15", "moss_tts_nano", "fish_15", "fish_s2", "metavoice",
    # drama3: no-reference voice is invented per prompt; runner clones house Chris instead.
    "drama3",
    # zonos3_small: ships no voices; without a reference the model invents one per prompt.
    "zonos3_small",
    # hojo_80m: voice.npz is token embeddings only and generate() requires a reference;
    # the no-reference run clones the house Chris (9.27 s cut, see the runner).
    "hojo_80m",
    # miratts: pure cloner; the no-reference run clones the house Chris
    # (runners/miratts_runner.py DEFAULT_REF), so it is cloning board only.
    "miratts",
    # Qwen3-TTS *Base* (both runtimes): no model-native preset voice -- Base is the
    # cloning checkpoint, so it is reference-only. CustomVoice (qwentts_06b_custom)
    # is the Qwen row with real preset timbres.
    "qwentts", "qwentts_06b", "qwentts_fast",
    # Sopro V2 Turbo has no model-native preset voice; both vocoder engines
    # require a reference wav and belong on the cloning board only.
    "sopro", "sopro_streaming",
    # No model-native preset voice: the no-reference run clones the house Chris
    # reference, so these are reference-only (cloning board). Their fallback was
    # jo.wav until 2026-07-29 -- see docs/known-issues.md.
    "f5tts", "indextts", "indextts25", "step_editx",
    # Reference-only: no model-native preset voice; the default lens clones house Chris.
    "firered3", "auk_base", "auk_flash",
    # VoxMel: continuation cloner, no preset; the no-reference run clones house Chris.
    "voxmel_06b", "voxmel_03b",
    # Same defect, caught in the follow-up pass: these stored the fallback as a bare
    # stem ("jo") rather than "jo.wav", so the first sweep's grep missed them.
    "neutts_air", "neutts_nano", "luxtts",
    "openvoice", "zipvoice", "zonos", "zonos2", "vibevoice_15b", "vibevoice_7b",
    "echo",
    # Voice design exists but holds no stable speaker across prompts (37.7 Hz median-F0
    # drift even with a pinned description, vs maya1 8.8) -> no honest preset voice.
    "breeze_tts2",
    # cosyvoice: pure zero-shot cloning, no model-native preset — its "default"
    # lens just clones the house ref (chris_hemsworth), like moss_tts.
    "cosyvoice",
    # miotts: pure zero-shot cloner (base64 ref), no model-native preset voice —
    # cloning board only, like cosyvoice. (Keep in sync with arena/build_manifest.py.)
    "miotts_01b", "miotts_06b",
    # wavtts: pure zero-shot cloner (ref wav + sibling .txt), no model-native preset —
    # its "default" lens clones the house ref, like cosyvoice. Cloning board only.
    "wavtts",
    # voxtream3: pure zero-shot cloner (wav only), no model-native preset —
    # its "default" lens clones the house ref. Cloning board only.
    "voxtream3",
}

# Speed-only models: they carry a real speed row on the per-rig leaderboard but
# must NOT appear on Listen / Scores / Arena, because their audio is identical to
# another tracked model (same weights, different runtime). kokoro_mlx is the MLX
# twin of `kokoro` — published so the M4 speed board shows MLX vs PyTorch-MPS
# side by side, but its clips/scores would just duplicate PyTorch Kokoro's.
# Filtered out in _ok_models (Listen + Scores) and arena/build_manifest.py (Arena);
# the Speed hub reads CSV rows directly, so the row still shows there.
SPEED_ONLY = {
    "kokoro_mlx",
    # qwentts (1.7B Base, stock qwen-tts runtime) has no publishable clip set. Its
    # default lens is a clone of the house reference, and that decode path runs away
    # on the longer prompts: a 2026-07-29 re-bench completed p1 on both devices, then
    # p2 hit the 600s cell timeout on cpu AND cuda (p3-p5 skipped). A runaway emits
    # ~655s of audio for a ~13s line, so a longer timeout buys garbage, not a clip.
    # Its only complete clip set is the pre-fix jo clone -- wrong voice -- so it is
    # held out of Listen/Scores/Arena and keeps its speed row. This is also literally
    # true in the SPEED_ONLY sense: qwentts_fast is the SAME checkpoint on the
    # CUDA-graph runtime, so the audio duplicates an already-tracked model.
    # It stays in NO_PRESET_VOICE above -- that describes what it IS (reference-only);
    # this describes what we can publish. Remove once the runaway is fixed.
    "qwentts",
    # qwentts_06b (0.6B Base) fails the same way, confirmed by bench on 2026-07-29:
    # cpu timed out on p1 (no cpu data at all); cuda cleared p1+p2 then timed out on
    # p3. Worse, its "successful" clips are junk -- p1 emitted 0.96s / 0.48s / 5.84s
    # of audio across three runs of the SAME sentence, so the stock path is broken
    # here, not merely slow. Never merged into a canonical; held so the row cannot
    # surface partial cuda-only timings or truncated audio.
    "qwentts_06b",
}

# Curated per-(model, voice-mode) QA findings, surfaced as a small badge + tooltip on
# the model's row in the Listen gallery and recorded in docs/known-issues.md.
# Each value is (kind, label, note): kind "note" renders a neutral badge for a
# by-design behavior heads-up; kind "warn" renders a red badge for an actual defect.
KNOWN_ISSUES = {
    # qwentts_fast/cloning (runaway) is fixed via non_streaming_mode=True and re-benched;
    # fish_s2/cloning (wrong reference) was re-benched with Chris on Linux.
    ("higgs_v3", "default"): (
        "note", "⟳ voice varies",
        "Default voice is sampled fresh per generation (no fixed preset) — each prompt's "
        "clip is a different speaker. Cloning stays consistent with the reference."
    ),
    ("dots_tts", "default"): (
        "note", "⟳ voice varies",
        "Default voice is sampled fresh per generation (no fixed preset) — each prompt's "
        "clip is a different speaker. Cloning stays consistent with the reference."
    ),
    ("vaniq", "default"): (
        "note", "⚠ onset words",
        "Swallows the leading consonant at the very start of an utterance — worst on /r/ "
        "(\"Run the browser…\" renders as \"When the browser…\", 3/3 seeds); a filler word "
        "in front fixes it. Also mis-phonemizes unusual tokens (\"pytest\" → \"piteous\"). "
        "Ordinary prose is clean: prompts 1-2 score 0.00 WER and prompt 3 beats the board "
        "median — nearly all of this model's WER comes from prompt 4."
    ),
    ("hojo_80m", "cloning"): (
        "warn", "⚠ clone doesn't hold ref",
        "Does not hold the house reference speaker: WavLM similarity to it is 0.83-0.87 at "
        "any reference length, barely above the 40M's preset voice (0.80) and below real "
        "cloners (0.93-0.99), with pitch well above the reference (by ear: sounds like a "
        "default voice). It is the model, not the runner: upstream infer.py gives the same "
        "result, and it does clone other voices (its own example 0.97, jo 0.92, tym 0.90). "
        "The reference is cut to 9.27 s because the full 15 s clip makes it read the "
        "reference transcript's tail aloud."
    ),
    ("miso", "default"): (
        "warn", "⚠ artifacts",
        "Audible artifacts/glitches across generations (by-ear QA, 2026-06-10) — the "
        "default voice character is good but the texture is rough; UTMOS sits in the "
        "bench's bottom half and long prompts can run on past the text (high WER)."
    ),
    ("miso", "cloning"): (
        "warn", "⟳ clone unstable",
        "Voice retention from the reference is stochastic shot-to-shot: at upstream "
        "sampling (temp 0.9/topk 50) the clone usually loses the reference voice, so the "
        "bench runs cloning at temp 0.7/topk 30, which holds the voice most of the time "
        "but can still drift on a given generation (by-ear A/B, 2026-06-10; SIM ranges "
        "0.03-0.74 across clips). The artifact-prone texture flagged on the default lens "
        "applies here too."
    ),
    ("longcat_1b", "default"): (
        "note", "⟳ voice varies",
        "Default voice is sampled fresh per generation (no fixed preset) — each prompt's "
        "clip is a different speaker. Cloning stays consistent with the reference."
    ),
    ("longcat_3p5b", "default"): (
        "note", "⟳ voice varies",
        "Default voice is sampled fresh per generation (no fixed preset) — each prompt's "
        "clip is a different speaker. Cloning stays consistent with the reference."
    ),
    ("longcat_3p5b", "cloning"): (
        "warn", "⟳ clone less reliable",
        "The 3.5B clone is weaker than the 1B despite the larger model: it can lose the "
        "reference voice on a generation (p1 SIM 0.63 vs the 1B's ~0.87 mean) and carries "
        "the same texture issues — by-ear A/B + Seed-style SIM (2026-06-14) make the 1B the "
        "recommended LongCat variant for cloning."
    ),
    # cosyvoice is NO_PRESET_VOICE -> renders only on the cloning board (its default
    # clips fall back there), so a single cloning-lens note avoids a doubled badge.
    ("cosyvoice", "cloning"): (
        "note", "⟳ length varies",
        "Output length is unstable by design: short prompts can collapse to under a "
        "second (p1) and long prompts over-generate — the model's LLM decoder has no "
        "hard length cap. Inherent CosyVoice behavior at upstream defaults, not a bench defect."
    ),
    # miotts is NO_PRESET_VOICE -> cloning board only (like cosyvoice). Only the 0.6B
    # shows the instability; the 0.1B sibling is clean, so it carries no badge.
    ("miotts_06b", "cloning"): (
        "note", "⟳ length varies",
        "Output length is unstable: on the short prompt (p1) the LLM-codec decoder "
        "over-generated to ~17 s, dragging that clip to UTMOS 1.34 / WER 0.43. Inherent "
        "MioTTS-0.6B behavior at upstream defaults (same class as cosyvoice), not a bench "
        "defect — the 0.1B sibling stays clean."
    ),
    # Add new entries here as QA surfaces them — use "warn" only for genuine defects.
}


def _issue_badge(model, mode):
    """Badge for a known (model, voice-mode) note/issue, or '' if none. Neutral for a
    by-design behavior note ('note'), red for an actual defect ('warn')."""
    entry = KNOWN_ISSUES.get((model, mode))
    if not entry:
        return ""
    kind, label, note = entry
    klass = "badge warn" if kind == "warn" else "badge"
    return f' <span class="{escape(klass)}" title="{escape(note)}">{escape(label)}</span>'

REPO = Path(__file__).parent
WORKTREE = REPO / "_gh-pages"
BRANCH = "gh-pages"

SCORES_CSV = REPO / "scoring" / "scores.csv"

WER_FAIL_THRESHOLD = 0.5  # mean WER above this flags a model row as "broken"


def _plain_rows(path):
    """csv.DictReader rows without report._read_csv's numeric coercion."""
    with Path(path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


HOSTED_SCORES_CSV = REPO / "scoring" / "hosted_scores.csv"  # paid-API scores (score_hosted.py)
# NAQ estimates vocal naturalness from 0 to 100 for each default-voice clip.
# Only the scores are public. The scorer stays private.
NAQ_SCORES_CSV = REPO / "scoring" / "naq_scores.csv"


def _naq_takes():
    """Return per-voice sets of five scores per English prompt, or None for legacy datasets."""
    path = NAQ_SCORES_CSV.with_name("naq_takes.csv")
    if not path.exists():
        return None
    voices = {}
    for row in _plain_rows(path):
        voice, pid = row["voice"], row["prompt_id"]
        prompts = voices.setdefault(voice, {})
        if pid not in NAQ_PROMPTS or pid in prompts:
            raise ValueError(f"Invalid or duplicate NAQ prompt: {voice} / {pid}")
        values = [float(row[f"take{i}"]) for i in range(1, 6) if row[f"take{i}"]]
        if any(not 0 <= v <= 100 for v in values):
            raise ValueError(f"Invalid NAQ score: {voice} / {pid}")
        prompts[pid] = values
    return voices


def _take_mean(prompts):
    if all(len(prompts.get(pid, ())) == 5 for pid in NAQ_PROMPTS):
        return round(sum(sum(prompts[pid]) for pid in NAQ_PROMPTS) / 20, 3)
    return None


class _ScoreLookup(dict):
    """Keep repeated takes separate from measurements of the Listen WAVs."""

    def __init__(self):
        super().__init__()
        self.takes = _naq_takes()


def _read_scores_csv():
    """Join the two independent score files by (directory, WAV filename)."""
    look = _ScoreLookup()
    for row in _plain_rows(SCORES_CSV) if SCORES_CSV.exists() else ():
        vals = {}
        for k in ("utmos", "wer", "sim"):
            v = row.get(k, "")
            vals[k] = float(v) if v not in ("", None) else None
        vals["health"] = (row.get("health", "") or "").strip()  # "" = clean / unscored
        look[(row["dir"], row["wav"])] = vals
    if NAQ_SCORES_CSV.exists():
        for row in _plain_rows(NAQ_SCORES_CSV):
            v = row.get("naq", "")
            look.setdefault((row["dir"], row["wav"]), {"utmos": None, "wer": None,
                                                        "sim": None, "health": ""})
            look[(row["dir"], row["wav"])]["naq"] = float(v) if v not in ("", None) else None
    return look


def _hosted_naq(mode="default"):
    """{hosted slug: mean NAQ over its scored takes}. Hosted rows in naq_scores.csv use
    the hosted/ layout, dir = "<slug>/<mode>" (local dirs never contain a slash)."""
    takes = _naq_takes()
    if mode == "default" and takes is not None:
        return {key.removeprefix("hosted:"): _take_mean(prompts)
                for key, prompts in takes.items() if key.startswith("hosted:")}
    acc = {}
    if NAQ_SCORES_CSV.exists():
        for row in _plain_rows(NAQ_SCORES_CSV):
            slug, _, m = row["dir"].partition("/")
            if m == mode and row.get("naq", "") not in ("", None):
                acc.setdefault(slug, []).append(float(row["naq"]))
    return {s: sum(v) / len(v) for s, v in acc.items()}


NAQ_PROMPTS = ("1", "2", "3", "4")  # English, local default voice only


def _model_scores(model, prompt_ids, dirs, look, *, check_naq=None):
    """Use Listen picks for clip metrics and the separate take set for repeated NAQ."""
    acc = {"utmos": [], "wer": [], "sim": []}
    health_flags = []
    sources = set()
    if check_naq is None:
        check_naq = dirs == LISTEN_DEFAULT_DIRS
    takes = getattr(look, "takes", None) if check_naq else None
    naq_values, pending = [], []
    unavailable = set(NAQ_PROMPTS) if check_naq else set()
    n = 0
    for pid in prompt_ids:
        picked = _pick_clip(dirs, model, pid)
        eligible = check_naq and pid in NAQ_PROMPTS
        if not picked:
            continue
        rel = picked[0]
        dname, wav = rel.split("/", 1)
        row = look.get((dname, wav))
        if row is not None or eligible:
            sources.add(dname)
        if eligible and takes is None:
            unavailable.discard(pid)
            value = row.get("naq") if row else None
            if value is not None and 0 <= value <= 100:
                naq_values.append(value)
            else:
                pending.append(rel)
        if row is None:
            continue
        n += 1
        for k in acc:
            if row.get(k) is not None:
                acc[k].append(row[k])
        for flag in (row.get("health") or "").split(";"):
            if flag:
                health_flags.append((pid, flag))
    out = {k: (sum(v) / len(v) if v else None) for k, v in acc.items()}
    # Never let a partial mean participate in sorting or the chart.
    out["naq"] = sum(naq_values) / len(naq_values) if naq_values and not pending else None
    out["naq_count"] = len(naq_values)
    out["pending"] = pending
    out["unavailable"] = sorted(unavailable)
    out["sources"] = sources
    out["health_flags"] = health_flags
    out["n"] = n
    if takes is not None:
        prompts = takes.get("local:" + model, {})
        out["naq"] = _take_mean(prompts)
        out["take_count"] = sum(map(len, prompts.values()))
        out["naq_count"] = sum(len(scores) == 5 for scores in prompts.values())
        out["unavailable"] = [pid for pid in NAQ_PROMPTS if len(prompts.get(pid, ())) < 5]
    return out


# ---- Cross-rig consolidation for the Listen/Speed landing -------------------
# Canonical dir name = "<rig>-<mode>". LISTEN publishes ONE clip per
# (model, voice-mode): audio is rig-independent (same weights → same output),
# so we source a single sample from the highest-fidelity GREEN rig and tag it.
# Cloning sources skip Mac — the Mac cloning run used a different reference voice
# (jo.wav, not chris_hemsworth_15s), so its clips aren't comparable here.
LISTEN_DEFAULT_DIRS = ("windows-default", "linux-default", "mac-default",
                       "windows-es-default")
LISTEN_CLONING_DIRS = ("windows-cloning", "linux-cloning", "windows-es-cloning")
LISTEN_DEVICE_PRIORITY = ("cuda", "mps", "cpu")  # prefer the GPU (fp16) path
SPEED_RIGS = (  # (rig slug, default dir, cloning dir)
    ("windows-5090", "windows-default", "windows-cloning"),
    ("linux-3090",   "linux-default",   "linux-cloning"),
    ("mac-m4",       "mac-default",     "mac-cloning"),
)
RIG_SHORT = {"windows-5090": "win", "linux-3090": "linux", "mac-m4": "mac"}


def _git(*args, cwd=REPO, check=True, capture=True):
    if capture:
        r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    else:
        r = subprocess.run(["git", *args], cwd=cwd, text=True)
    if check and r.returncode != 0:
        msg = (r.stderr or r.stdout or "").strip() if capture else ""
        raise SystemExit(f"git {' '.join(args)} failed (cwd={cwd}):\n{msg}")
    return (r.stdout or "").strip()


def _branch_exists_local(branch):
    return bool(_git("branch", "--list", branch).strip())


def _branch_exists_remote(branch):
    return bool(_git("ls-remote", "--heads", "origin", branch, check=False).strip())


def _count_published():
    if not WORKTREE.exists():
        return 0
    return sum(
        1 for d in WORKTREE.iterdir()
        if d.is_dir() and not d.name.startswith(".") and (d / "index.html").exists()
    )


def ensure_worktree():
    """Ensure _gh-pages/ exists and is checked out to the gh-pages branch."""
    _git("worktree", "prune", check=False)

    if WORKTREE.exists() and (WORKTREE / ".git").exists():
        cur = _git("branch", "--show-current", cwd=WORKTREE)
        if cur != BRANCH:
            raise SystemExit(f"_gh-pages/ is on branch '{cur}', expected '{BRANCH}'.")
        return

    if _branch_exists_local(BRANCH):
        print(f"Adding worktree from local '{BRANCH}' branch...")
        _git("worktree", "add", str(WORKTREE), BRANCH)
        return

    if _branch_exists_remote(BRANCH):
        print(f"Adding worktree tracking origin/{BRANCH}...")
        _git("worktree", "add", "-b", BRANCH, str(WORKTREE), f"origin/{BRANCH}")
        return

    print(f"No '{BRANCH}' branch found — creating it as an orphan...")
    # git 2.42+ supports `git worktree add --orphan`; fall back if older.
    r = subprocess.run(
        ["git", "worktree", "add", "--orphan", "-b", BRANCH, str(WORKTREE)],
        cwd=REPO, capture_output=True, text=True,
    )
    if r.returncode != 0:
        # Older git path: detach worktree, then checkout --orphan, then wipe.
        _git("worktree", "add", "--detach", str(WORKTREE), "HEAD")
        _git("checkout", "--orphan", BRANCH, cwd=WORKTREE)
        for item in WORKTREE.iterdir():
            if item.name == ".git":
                continue
            shutil.rmtree(item) if item.is_dir() else item.unlink()
        _git("rm", "-rf", "--cached", ".", cwd=WORKTREE, check=False)

    (WORKTREE / ".nojekyll").write_text("")
    (WORKTREE / "README.md").write_text(
        "# TTS Bench — Published Runs\n\n"
        "This branch hosts the static HTML reports + audio for "
        "[tts-bench](https://github.com/5uck1ess/tts-bench).\n"
        "Open `index.html` for the run list.\n",
        encoding="utf-8",
    )
    _git("add", "-A", cwd=WORKTREE)
    _git("commit", "-m", f"Initialize {BRANCH} branch", cwd=WORKTREE)


def _copy_branding_assets():
    """Copy the favicon into _gh-pages/ (the logo itself is inlined by report.page_top)."""
    src_dir = REPO / "assets"
    if not src_dir.exists():
        return
    for name in ("logo-mark.svg",):
        src = src_dir / name
        if src.exists():
            shutil.copy2(src, WORKTREE / name)


FAVICON_LINK = (
    '<link rel="icon" type="image/svg+xml" href="logo-mark.svg">'
    '<link rel="icon" type="image/png" sizes="32x32" href="favicon.png">'
    '<link rel="apple-touch-icon" sizes="180x180" href="favicon-180.png">'
)


def _canonical_dir(name):
    """Return WORKTREE/name if it's a published run dir (has results.csv), else None."""
    d = WORKTREE / name
    return d if (d.is_dir() and _is_bench_csv(d / "results.csv")) else None


def _ok_models(name):
    """Set of models with >=1 successful row in a canonical dir (empty if absent)."""
    d = _canonical_dir(name)
    if not d:
        return set()
    try:
        # SPEED_ONLY models are dropped here so Listen + Scores (which derive their
        # model sets from _ok_models) never show them; the Speed hub bypasses this.
        return {r["model"] for r in _read_csv(d / "results.csv") if r["ok"]} - SPEED_ONLY
    except Exception as e:  # a broken CSV must be VISIBLE — it hides a whole rig
        print(f"WARNING: failed to read {d / 'results.csv'} — its models will be "
              f"missing from the site: {type(e).__name__}: {e}", file=sys.stderr)
        return set()


def _all_prompt_ids(dirs):
    """Sorted union of prompt ids across the given canonical dirs."""
    ids = set()
    for name in dirs:
        d = _canonical_dir(name)
        if not d:
            continue
        try:
            ids |= {r["prompt_id"] for r in _read_csv(d / "results.csv")}
        except Exception as e:  # same visibility rule as _ok_models
            print(f"WARNING: failed to read {d / 'results.csv'} — its prompts are "
                  f"missing from the site: {type(e).__name__}: {e}", file=sys.stderr)
    return _sort_prompt_ids(ids)


def _pick_clip(dirs, model, pid):
    """Highest-priority existing wav for (model, prompt) across dirs (in order).
    Within a dir, prefer the GPU path. Returns (relpath_from_root, rig_short, dev) or None."""
    for name in dirs:
        d = _canonical_dir(name)
        if not d:
            continue
        rig = (_read_meta(d) or {}).get("rig")
        for dev in LISTEN_DEVICE_PRIORITY:
            wav = d / f"{model}_{dev}_p{pid}.wav"
            if wav.exists():
                return (f"{name}/{wav.name}", RIG_SHORT.get(rig, rig or "?"), dev)
    return None


_LISTEN_GUIDE = guide(
    'Choose <strong>By prompt</strong> to hear the same sentence across models or '
    '<strong>By model</strong> to hear one voice across prompts. Only one clip plays at a time. '
    'Local clips come from the first available rig in Windows, Linux, Mac order. '
    'For hosted APIs, switch takes beside the player. '
    'Cloning uses different reference speakers for local models and hosted APIs. '
    'Play the reference above each group to hear its target.'
)

NAV = (("index", "Overview"), ("listen", "Listen"), ("scores", "Scores"), ("speed", "Speed"),
       ("hosted", "Hosted APIs"), ("capabilities", "Capabilities"), ("archive", "Archive"))


# The arena is an external link, not a data view, so it opens in a new tab.
SITE_LINKS = tuple(("./" if slug == "index" else f"{slug}.html", label) for slug, label in NAV) + (
    ("https://5uck1ess-tts-arena.hf.space", "Vote ↗"),)


def _site_top(active, title, sub="", tools=True):
    """Site bar and page head for a top-level page; `active` is its slug in NAV."""
    href = "./" if active == "index" else f"{active}.html"
    return page_top(title, SITE_LINKS, active=href, home="./", sub=sub, tools=tools)


# Listen-page behaviour layered on top of the shared SCRIPT: single-play audio,
# the view toggle, filter-opens-collapsed-sections, and hash-jump expansion.
_LISTEN_SCRIPT = '''<script>
(function(){
  // Audio-comparison UX: only one clip plays at a time. 'play' doesn't bubble → capture.
  document.addEventListener('play', function(e){
    document.querySelectorAll('audio').forEach(function(a){ if(a !== e.target) a.pause(); });
  }, true);

  // View toggle: By prompt / By model.
  var byPrompt = document.getElementById('view-by-prompt');
  var byModel  = document.getElementById('view-by-model');
  var views = document.querySelectorAll('[data-view]');
  views.forEach(function(b){
    b.addEventListener('click', function(){
      pickOne(views, b);
      if(byPrompt) byPrompt.style.display = (b.dataset.view === 'by-prompt') ? '' : 'none';
      if(byModel)  byModel.style.display  = (b.dataset.view === 'by-model')  ? '' : 'none';
    });
  });

  var f = document.getElementById('filter');
  var sources = document.querySelectorAll('[data-listen-source]');
  var source = 'both';
  function matches(node){
    return source === 'both' || node.dataset.origin === source;
  }
  function refresh(){
    var q = f.value.trim().toLowerCase();
    var count = 0;
    byModel.querySelectorAll('details.panel').forEach(function(d){
      var hit = matches(d) && d.dataset.search.includes(q);
      d.hidden = !hit;
      if(hit) count++;
      if(hit && q) d.open = true;
    });
    byPrompt.querySelectorAll('details.panel').forEach(function(d){
      var total = 0;
      d.querySelectorAll('.subsection').forEach(function(section){
        var n = 0;
        section.querySelectorAll('tbody tr').forEach(function(row){
          row.hidden = !matches(row) || !row.dataset.search.includes(q);
          if(!row.hidden) n++;
        });
        section.hidden = !n;
        section.querySelector('.sub-head .muted').textContent = '(' + n + ')';
        total += n;
      });
      d.hidden = !total;
      var jump = byPrompt.querySelector('a[href="#' + d.id + '"]');
      if(jump) jump.hidden = !total;
      if(total && q) d.open = true;
    });
    var jumpers = byPrompt.querySelector('.prompt-jumper');
    if(jumpers) jumpers.hidden = !count;
    document.getElementById('listen-result').textContent = count ?
      count + (count === 1 ? ' model' : ' models') : 'No models match. Try another name or source.';
    document.querySelectorAll('audio').forEach(function(a){
      if(!a.paused && a.closest('[hidden]')) a.pause();
    });
  }
  sources.forEach(function(b){
    b.addEventListener('click', function(){
      source = b.dataset.listenSource;
      pickOne(sources, b);
      refresh();
    });
  });
  f.addEventListener('input', refresh);
  document.getElementById('reset-sort').addEventListener('click', refresh);
  document.addEventListener('change', function(e){
    if(e.target.matches('.listen-take')){
      var player = e.target.previousElementSibling;
      var playing = !player.paused;
      player.src = e.target.value;
      if(playing) player.play().catch(function(){});
    }
  });
  refresh();

  // Prompt-jumper anchors expand their target prompt.
  function openHash(){
    var h = location.hash.slice(1);
    if(!h) return;
    if(h === 'hosted'){
      var hosted = document.querySelector('[data-listen-source="hosted"]');
      if(hosted) hosted.click();
      return;
    }
    var clone = h.startsWith('clone-api-');
    var d = document.getElementById(h.replace(/^clone-api-/, 'm-api-'));
    if(!d || d.tagName !== 'DETAILS') return;
    if(d.hidden || (byModel.contains(d) && f.value)){
      f.value = '';
      if(sources.length) sources[0].click();
      else refresh();
    }
    d.open = true;
    if(byPrompt.contains(d)){
      document.querySelector('[data-view="by-prompt"]').click();
      d.scrollIntoView();
    }
    if(byModel && byModel.contains(d)){  // homepage links to one model's clips
      document.querySelector('[data-view="by-model"]').click();
      var target = clone && d.querySelector('.subsection.cloning');
      (target || d).scrollIntoView();
    }
  }
  window.addEventListener('hashchange', openHash);
  openHash();
})();
</script>'''


def _audio_name(model, sources):
    """Use the picked WAV directories, including Linux fallbacks, for audio labels."""
    if model != "pocket":
        return _display_name(model)
    names = {_run_model_name(model, WORKTREE / d, _read_meta(WORKTREE / d), "audio")
             for d in sources}
    if len(names) == 1:
        return names.pop()
    return "Pocket-TTS (mixed sources)" if names else "Pocket-TTS"


def _hosted_takes(slug, mode, pid):
    """Use only public recordings, including on builds without provider credentials."""
    folder = WORKTREE / "hosted" / slug / mode
    return [(t, wav.relative_to(WORKTREE).as_posix()) for t in (1, 2, 3)
            if (wav := folder / f"p{pid}_t{t}.wav").is_file()]


def build_listen():
    """Build listen.html — one consolidated gallery: every model on every prompt,
    one local clip from the best available rig plus the published API takes."""
    from scripts.hosted.catalog import CATALOG

    hosted_names = {"api-" + slug: info[0] for slug, info in CATALOG.items()}
    takes = {}

    def hosted_clips(mode):
        clips = {}
        for slug in CATALOG:
            for pid in PROMPT_INFO:
                paths = _hosted_takes(slug, mode, pid)
                if paths:
                    first = paths[0][1]
                    takes[first] = paths
                    clips.setdefault("api-" + slug, {})[pid] = (first, "API", "")
        return clips

    api_default = hosted_clips("default")
    api_cloning = hosted_clips("cloning")
    api_ref = "hosted/_reference.wav" if (WORKTREE / "hosted/_reference.wav").is_file() else None
    prompts = _sort_prompt_ids(set(_all_prompt_ids(LISTEN_DEFAULT_DIRS + LISTEN_CLONING_DIRS))
                               | {pid for mp in [*api_default.values(), *api_cloning.values()] for pid in mp})
    raw_default = set().union(*(_ok_models(n) for n in LISTEN_DEFAULT_DIRS)) if LISTEN_DEFAULT_DIRS else set()
    raw_cloning = set().union(*(_ok_models(n) for n in LISTEN_CLONING_DIRS)) if LISTEN_CLONING_DIRS else set()
    # No-preset models clone the reference even in their "default" run, so their
    # default sample is a Chris clone, not a real default voice — show them only
    # under Cloning. Drop them from Default; fold them into the cloning set.
    default_models = raw_default - NO_PRESET_VOICE
    cloning_models = raw_cloning | (NO_PRESET_VOICE & (raw_default | raw_cloning))

    # The target voice every cloning model imitates. publish() stages the source
    # clip into each cloning run dir as _reference.wav; embed it at the top of the
    # Cloning group so each clone can be A/B'd against what it was trying to match.
    cloning_ref = None
    for n in LISTEN_CLONING_DIRS:
        cd = _canonical_dir(n)
        if cd and (cd / "_reference.wav").exists():
            cloning_ref = f"{n}/_reference.wav"
            break

    def _by_name(models):
        return sorted(models, key=lambda m: (hosted_names.get(m) or _display_name(m)).lower())

    # Pick each clip once, then render it into both the by-prompt and by-model views.
    def _clips_for(dirs, models):
        picked = {}  # model -> {pid: (src, rig_short, dev)}
        for m in models:
            mp = {pid: c for pid in prompts if (c := _pick_clip(dirs, m, pid))}
            if mp:
                picked[m] = mp
        return picked

    def _cloning_clips(models):
        """Cloning clips, from the cloning dirs. A no-preset model benched only in
        default mode (e.g. vibevoice_15b) cloned the reference there, so fall back
        to its default-dir clip so it still appears under Cloning."""
        picked = {}
        for m in models:
            mp = {pid: c for pid in prompts if (c := _pick_clip(LISTEN_CLONING_DIRS, m, pid))}
            if not mp and m in NO_PRESET_VOICE:
                mp = {pid: c for pid in prompts if (c := _pick_clip(LISTEN_DEFAULT_DIRS, m, pid))}
            if mp:
                picked[m] = mp
        return picked

    default_clips = {**_clips_for(LISTEN_DEFAULT_DIRS, default_models), **api_default}
    cloning_clips = _cloning_clips(cloning_models)

    @cache  # Only for this build. A later build may pick up replacement WAVs.
    def _clip_name(model, directory):
        return hosted_names.get(model) or _audio_name(model, [directory])

    def _audio(src):
        player = f'<audio controls preload="none" src="{escape(src)}"></audio>'
        if len(takes.get(src, ())) > 1:
            options = "".join(f'<option value="{escape(path)}">Take {number}</option>'
                              for number, path in takes[src])
            player += f'<select class="listen-take field" aria-label="Choose recording">{options}</select>'
        return player

    def _attrs(m, name):
        origin = "hosted" if m in hosted_names else "local"
        return f'data-origin="{origin}" data-search="{escape((name + " " + m).lower())}"'

    def _src_cell(rig_short, dev):
        if rig_short == "API":
            return '<td><span class="badge hosted">Hosted API</span></td>'
        return f'<td class="dev">{escape(rig_short)}·{escape(dev)}</td>'

    def _badges(m):
        bs = []
        kind = MODEL_KIND.get(m)
        if kind == "cloning":
            bs.append('<span class="badge">clones</span>')
        elif kind == "predefined":
            bs.append('<span class="badge">preset</span>')
        if m in MODEL_MULTILINGUAL:
            bs.append('<span class="badge">multilingual</span>')
        return "".join(bs)

    # ---- VIEW 1: by prompt (compare every model on one sentence) ----
    def _prompt_section(title, clips_by_model, pid, mode, accent=False, ref_src=None):
        rows = [(m, clips_by_model[m][pid]) for m in _by_name(clips_by_model)
                if pid in clips_by_model[m]]
        if not rows:
            return ""
        b = [f'<div class="subsection{" cloning" if accent else ""}">',
             f'<h3 class="sub-head">{escape(title)} '
             f'<span class="muted">({len(rows)})</span></h3>']
        if ref_src:
            b.append('<div class="ref-row"><span class="ref-label">Reference voice</span>'
                     f'{_audio(ref_src)}<span class="muted">what each clone imitates</span></div>')
        b.append('<table><thead><tr><th>Model</th><th>Size</th>'
                 '<th>Source</th><th>Audio</th></tr></thead><tbody>')
        for (m, (src, rig_short, dev)) in rows:
            name = _clip_name(m, src.split("/", 1)[0])
            b.append(f'<tr {_attrs(m, name)}>'
                     f'<td>{escape(name)}{_issue_badge(m, mode)}</td>'
                     f'<td class="muted">{escape(MODEL_SIZE.get(m, "—"))}</td>'
                     f'{_src_cell(rig_short, dev)}'
                     f'<td>{_audio(src)}</td></tr>')
        b.append('</tbody></table></div>')
        return "".join(b)

    bp = ['<div id="view-by-prompt">']
    if len(prompts) > 3:
        bp.append('<nav class="prompt-jumper">Jump to: '
                  + " ".join(f'<a href="#p{escape(pid)}">P{escape(pid)}</a>' for pid in prompts)
                  + '</nav>')
    for i, pid in enumerate(prompts):
        summ = f'Prompt {escape(pid)}'
        ptext = PROMPT_INFO.get(pid)
        if ptext:
            lang, text = ptext
            summ += f' <span class="summ-text">[{escape(lang)}] "{escape(text)}"</span>'
        bp.append(f'<details class="panel" id="p{escape(pid)}"{" open" if i == 0 else ""}>'
                  f'<summary>{summ}</summary>')
        bp.append(_prompt_section("Default voice", default_clips, pid, "default"))
        bp.append(_prompt_section(f"Cloning — {HOUSE_REF_LABEL}", cloning_clips, pid, "cloning",
                                  accent=True, ref_src=cloning_ref))
        bp.append(_prompt_section("Cloning — Hosted APIs", api_cloning, pid, "cloning",
                                  accent=True, ref_src=api_ref))
        bp.append('</details>')
    bp.append('</div>')

    # ---- VIEW 2: by model (audition one model across prompts) ----
    def _model_section(title, pid_clips, model, mode, group_name, accent=False, ref_src=None):
        if not pid_clips:
            return ""
        b = [f'<div class="subsection{" cloning" if accent else ""}">',
             f'<h3 class="sub-head">{escape(title)}{_issue_badge(model, mode)}</h3>']
        if ref_src:
            b.append(f'<div class="ref-row"><span class="ref-label">Reference voice</span>'
                     f'{_audio(ref_src)}</div>')
        b.append('<table><thead><tr><th>Prompt</th><th>Source</th>'
                 '<th>Audio</th></tr></thead><tbody>')
        for pid in prompts:
            if pid not in pid_clips:
                continue
            src, rig_short, dev = pid_clips[pid]
            # Show the source version per clip when the group spans releases.
            name = _clip_name(model, src.split("/", 1)[0])
            detail = f' · {escape(name)}' if name != group_name else ""
            b.append(f'<tr><td>P{escape(pid)}{detail}</td>'
                     f'{_src_cell(rig_short, dev)}<td>{_audio(src)}</td></tr>')
        b.append('</tbody></table></div>')
        return "".join(b)

    bm = ['<div id="view-by-model" style="display:none">']
    for m in _by_name(set(default_clips) | set(cloning_clips) | set(api_cloning)):
        rel = _release_label(m)
        meta = escape(MODEL_SIZE.get(m, "—")) + (f' · {escape(rel)}' if rel else "")
        sources = {clip[0].split("/", 1)[0] for group in (default_clips, cloning_clips)
                   for clip in group.get(m, {}).values()}
        group_name = hosted_names.get(m) or _audio_name(m, sources)
        if m in hosted_names:
            meta = '<span class="badge hosted">Hosted API</span>'
        bm.append(f'<details class="panel" id="m-{escape(m)}" {_attrs(m, group_name)}><summary>{escape(group_name)} '
                  f'<span class="summary-meta">{meta}</span> '
                  f'{_badges(m)}{_issue_badge(m, "default")}{_issue_badge(m, "cloning")}</summary>')
        bm.append(_model_section("Default voice", default_clips.get(m, {}), m, "default", group_name))
        bm.append(_model_section(f"Cloning — {HOUSE_REF_LABEL}", cloning_clips.get(m, {}), m, "cloning", group_name,
                                 accent=True, ref_src=cloning_ref))
        bm.append(_model_section(f"Cloning — {group_name}", api_cloning.get(m, {}), m, "cloning",
                                 group_name, accent=True, ref_src=api_ref))
        bm.append('</details>')
    bm.append('</div>')

    switch = segmented("Model source", "listen-source", [
        ("both", "Both"), ("local", '<i class="key"></i>Local'),
        ("hosted", '<i class="key hosted"></i>Hosted APIs')]) if takes else ""
    out = ['<!doctype html>',
           '<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
           '<title>tts-bench — Listen</title>',
           FAVICON_LINK, STYLE,
           '</head><body>', _site_top("listen", "Listen"), _LISTEN_GUIDE,
           '<div class="pickers">' + segmented("Group clips", "view", [
               ("by-prompt", "By prompt"), ("by-model", "By model")]) + switch +
           '<span class="muted" id="listen-result" role="status"></span></div>',
           "".join(bp), "".join(bm),
           SCRIPT, _LISTEN_SCRIPT, '</body></html>']
    (WORKTREE / "listen.html").write_text("\n".join(out), encoding="utf-8")


_SPEED_GUIDE = guide(
    '<strong>TTFA</strong> = time to first audio (lower is better). '
    '<strong>RTFx</strong> = realtime speed (× realtime; higher is better). '
    '<strong>Cold</strong> = first run after load; <strong>warm</strong> = subsequent runs. '
    'Pick a rig below — each shows its default-voice and cloning runs. Tables default to '
    '<strong>warm RTFx, fastest first</strong>; click any column header to re-sort. '
    'Audio is on the <a href="listen.html">Listen</a> page.'
)

_RIG_TAB_SCRIPT = '''<script>
(function(){
  var tabs = document.querySelectorAll('#rig-tabs button');
  var panels = document.querySelectorAll('.rig-panel');
  function show(rig){
    panels.forEach(function(p){ p.style.display = (p.dataset.rig === rig) ? '' : 'none'; });
  }
  tabs.forEach(function(t){
    t.addEventListener('click', function(){ pickOne(tabs, t); show(t.dataset.rig); });
  });
})();
</script>'''

# Default/Cloning toggle. Composes with the rig toggle: a subsection is on screen
# only when its rig-panel is the active rig AND its data-mode is the active mode.
# This script governs data-mode visibility across every panel at once, so the
# already-correct subsection is showing the moment a rig becomes visible.
_MODE_TAB_SCRIPT = '''<script>
(function(){
  var tabs = document.querySelectorAll('#mode-tabs button');
  var subs = document.querySelectorAll('.subsection[data-mode]');
  function show(mode){
    subs.forEach(function(s){ s.style.display = (s.dataset.mode === mode) ? '' : 'none'; });
  }
  tabs.forEach(function(t){
    t.addEventListener('click', function(){ pickOne(tabs, t); show(t.dataset.mode); });
  });
})();
</script>'''


def _picker(label, attr, options, id_=""):
    """A segmented control with its label beside it, for a .pickers row."""
    return (f'<div class="picker"><span class="picker-label">{label}</span>'
            f'{segmented(label, attr, options, id_)}</div>')


def _mode_picker():
    return _picker("Voice", "mode", [("default", "Default voice"), ("cloning", "Cloning")], "mode-tabs")


def build_speed_hub():
    """Build speed.html — speed leaderboard with a Default/Cloning mode toggle and
    rig tabs. Mode is the primary axis: pick Cloning and the top row of the
    (RTF-sorted) table is the fastest cloning model on that rig. Each rig panel
    holds both mode subsections; the mode toggle shows one at a time across rigs."""
    rig_slugs, panels, rtf_idx = [], [], 5
    has_cloning = False  # only render the mode toggle if some rig actually has cloning data
    for (rig, dname, cname) in SPEED_RIGS:
        ddir, cdir = _canonical_dir(dname), _canonical_dir(cname)
        if not ddir and not cdir:
            continue
        hidden = "" if not rig_slugs else ' style="display:none"'
        block = [f'<section class="rig-panel" data-rig="{escape(rig)}"{hidden}>']
        block.append(f'<div class="meta"><code>{escape(rig)}</code> '
                     f'{escape(_rig_summary(_read_meta(ddir or cdir)))}</div>')
        # One subsection per mode, tagged data-mode so the mode toggle can show
        # exactly one at a time. Default visible; cloning hidden until toggled.
        for (mkey, label, d) in (("default", "Default voice", ddir),
                                 ("cloning", "Cloning", cdir)):
            accent = " cloning" if mkey == "cloning" else ""
            vis = "" if mkey == "default" else ' style="display:none"'
            rows = None
            if d:
                try:
                    rows = _read_csv(d / "results.csv")
                except Exception:
                    rows = None
            if not rows:
                # Keep the slot so switching modes never lands on a blank page.
                block.append(f'<div class="subsection{accent}" data-mode="{mkey}"{vis}>'
                             f'<h3 class="sub-head">{escape(label)} '
                             f'<span class="muted">· no runs on this rig</span></h3></div>')
                continue
            if mkey == "cloning":
                has_cloning = True
            ctx = _build_context(rows, d, _read_meta(d))
            table_html, rtf_idx = _speed_table_html(ctx)
            block.append(f'<div class="subsection{accent}" data-mode="{mkey}"{vis}>')
            block.append(f'<h3 class="sub-head">{escape(label)} '
                         f'<span class="muted">· {len(ctx["models_seen"])} models · '
                         f'sorted fastest first · '
                         f'<a href="{escape(d.name)}/index.html">full report ↗</a></span></h3>')
            block.append(score_chart([
                ("rtf", "Speed (RTFx warm) ↑", {"decimals": 1, "unit": "×"}),
                ("ttfa", "First audio (warm) ↓", {"dir": "asc", "decimals": 0, "unit": " ms"})],
                label="Top 15 fastest"))
            block.append(table_html)
            block.append('</div>')
        block.append('</section>')
        rig_slugs.append(rig)
        panels.append("".join(block))

    out = ['<!doctype html>',
           '<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
           '<title>tts-bench — Speed</title>',
           FAVICON_LINK, STYLE,
           '</head><body>', _site_top("speed", "Speed"), _SPEED_GUIDE,
           '<div class="pickers">']
    if has_cloning:
        out.append(_mode_picker())
    out.append(_picker("Rig", "rig", [(rig, escape(rig)) for rig in rig_slugs], "rig-tabs"))
    out.append('</div>')
    out.extend(panels)
    out.append(f'<script>window.__defaultSort = {{colIdx: {rtf_idx}, dir: -1}};</script>')
    out.append(SCRIPT)
    out.append(_RIG_TAB_SCRIPT)
    if has_cloning:
        out.append(_MODE_TAB_SCRIPT)
    out.append(SCORE_CHART_SCRIPT)
    out.append('</body></html>')
    (WORKTREE / "speed.html").write_text("\n".join(out), encoding="utf-8")


_SCORES_GUIDE = guide(
    '<strong>NAQ</strong> estimates how human the delivery sounds on a 0–100 scale. '
    'Higher scores indicate more natural speech. Small gaps can depend on the prompt. '
    'NAQ averages five takes for each of four English prompts. '
    'Unavailable means no scored takes. Only complete averages are ranked. '
    '<strong>UTMOS</strong> = predicted naturalness, mostly how clean the audio is (higher better); '
    '<strong>WER</strong> = ASR word-error rate vs the intended text — a '
    '<em>failure-detector</em>, not a fine ranking (lower better); '
    '<strong>SIM</strong> = speaker similarity to the cloned reference '
    '(the house reference, higher better); '
    '<strong>Health</strong> = deterministic defect triage of the published clip '
    '(⚠ flags long internal silence / clipping / dead audio — a "go listen" cue, '
    'not a score). Switch '
    '<strong>Default</strong> / <strong>Cloning</strong> below; click any header to '
    're-sort. Other local metrics use the clips on '
    '<a href="listen.html">Listen</a>. <strong>Hosted APIs</strong> (paid, default voice only) '
    'can be shown beside the local models: same prompts and scorers, other metrics use 3 takes per '
    'prompt. Human votes are the preference ground truth; '
    'these objective metrics are backstops.'
)


def _naq_cell(agg):
    """Only a complete local average gets a numeric key for sorting and charts."""
    count = agg["naq_count"]
    total = count + len(agg["pending"])
    note = f"{count}/{total} scored"
    if agg["unavailable"]:
        note += ". No WAV for prompts " + ", ".join(agg["unavailable"])
    if "take_count" in agg:
        count, total = agg["take_count"], 20
        note = f"{count}/20 takes scored"
        if agg["unavailable"]:
            note += ". Incomplete prompts: " + ", ".join(agg["unavailable"])
    value = agg["naq"]
    if value is None:
        label = f"Pending ({count}/{total})" if total else "Unavailable"
        if "take_count" in agg:
            label = f"Incomplete ({count}/20)" if count else "Unavailable"
        return (f'<td class="num muted" data-metric="naq" title="{escape(note)}" '
                f'data-sort="">{label}</td>')
    return (f'<td class="num" data-metric="naq" title="{escape(note)}" '
            f'data-sort="{value:.4f}">{pareto.format_naq(value)}</td>')


def _health_cell(flags):
    """Render the Health column cell from [(prompt_id, flag), ...] over a model's
    picked clips. "" of flags ⇒ a muted ✓; otherwise a ⚠ badge naming the flag(s)
    and which prompt(s). data-sort = flag count so the column sorts clean-first."""
    if not flags:
        return '<td class="num" data-sort="0"><span class="yes">✓</span></td>'
    by_flag = {}
    for pid, f in flags:
        by_flag.setdefault(f, []).append(pid)
    label = "; ".join(f'{f} ({",".join(sorted(set(pids)))})'
                      for f, pids in sorted(by_flag.items()))
    return (f'<td class="num" data-sort="{len(flags)}">'
            f'<span class="health-flag" title="mechanical defect in the published clip '
            f'(long internal silence / clipping / dead audio / head = opening words missing) — listen before trusting">'
            f'⚠ {escape(label)}</span></td>')


def _scores_table(models, dirs, look, columns, fallback_dirs=None, fallback_models=frozenset(),
                  show_health=True, hosted=None):
    """One sortable table. columns = list of (metric_key, header, higher_better).
    Rows aggregated per model; WER>threshold rows get the 'flagged' class.
    show_health appends a non-ranking Health triage column (clip/silent/gap, plus head from the WER pass).
    fallback_dirs/fallback_models: for NO_PRESET_VOICE models on the cloning board,
    append default dirs so a model benched only in default mode still appears.
    hosted: {display name: aggregate} from scripts.hosted.catalog — paid APIs added as rows
    tagged data-src="hosted" (the page's Local / Hosted / Both switch shows or hides them)."""
    # Numeric headers get class="num" so they right-align over their right-aligned
    # number cells (td.num); a plain <th> is left-aligned and visibly drifts off its
    # column on wide screens where each column is stretched.
    head = '<th>Model</th><th>Size</th><th>Released</th>' + "".join(
        f'<th class="num">{escape(h)} {"↑" if up else "↓"}</th>' for (_k, h, up) in columns)
    if show_health:
        head += '<th class="num">Health</th>'
    body = []
    aggs = []
    check_naq = any(k == "naq" for k, _, _ in columns)
    prompt_ids = _all_prompt_ids(dirs)
    for m in sorted(models, key=lambda x: _display_name(x).lower()):
        eff_dirs = dirs
        if fallback_dirs and m in fallback_models:
            eff_dirs = tuple(dirs) + tuple(fallback_dirs)
        ids = prompt_ids if eff_dirs == dirs else _all_prompt_ids(eff_dirs)
        agg = _model_scores(m, ids, eff_dirs, look, check_naq=check_naq)
        if agg["pending"]:
            print(f"WARNING: {m} NAQ pending for {', '.join(agg['pending'])}", file=sys.stderr)
        if agg["unavailable"]:
            reason = "incomplete" if "take_count" in agg else "unavailable (no WAV)"
            print(f"{m} NAQ {reason} for prompts {', '.join(agg['unavailable'])}",
                  file=sys.stderr)
        if agg["n"] == 0 and not check_naq:
            continue
        aggs.append((m, agg))
    rows = [(m, agg, "local") for m, agg in aggs]
    rows += [(name, {**agg, "health_flags": agg["flags"]}, "hosted")
             for name, agg in sorted((hosted or {}).items(), key=lambda kv: kv[0][0].lower())]
    for (m, agg, src) in rows:
        flagged = agg.get("wer") is not None and agg["wer"] > WER_FAIL_THRESHOLD
        cls = (' class="flagged"' if flagged else "") + f' data-src="{src}"'
        if src == "hosted":
            name, model_id, mtitle = m
            cells = [f'<td data-name="{escape(name)}" data-model="{escape(model_id)}" '
                     f'title="{escape(mtitle)}">{escape(name)}'
                     f'<code class="model-id">{escape(model_id)}</code> '
                     '<span class="badge hosted">hosted API</span></td>',
                     '<td class="muted" data-sort="">API</td>', '<td class="muted" data-sort="">—</td>']
        else:
            cells = [f'<td>{escape(_audio_name(m, agg["sources"]))}</td>',
                     _size_td(m), _release_td(m)]
        for (k, _h, _up) in columns:
            v = agg.get(k)
            if k == "naq" and src == "local":
                cells.append(_naq_cell(agg))
                continue
            if v is None:
                cells.append(f'<td class="num muted" data-metric="{escape(k)}" '
                             'data-sort="">—</td>')
            else:
                shown = pareto.format_naq(v) if k == "naq" else f"{v:.3f}"
                cells.append(f'<td class="num" data-metric="{escape(k)}" '
                             f'data-sort="{v:.4f}">{shown}</td>')
        if show_health:
            if src == "local" and not agg["n"]:
                cells.append('<td class="num muted" data-sort="">—</td>')
            else:
                cells.append(_health_cell(agg.get("health_flags", [])))
        body.append(f'<tr{cls}>' + "".join(cells) + '</tr>')
    if not body:
        return '<p class="muted">No scored models yet.</p>'
    return (f'<div class="table-scroll"><table><thead><tr>{head}</tr></thead><tbody>'
            + "".join(body) + '</tbody></table></div>')


# Bar chart shared by the Scores page and the Hosted page: it reads the first table in its
# .subsection (cells marked data-metric, values in data-sort), so chart and table never disagree.
SCORE_CHART_SCRIPT = '''<script>
(function(){
  var limit = 15;
    var metricDomains = {
        utmos: {min: 0, max: 5},
        naq: {min: 0, max: 100},
        sim: {min: -1, max: 1}
    };
  document.querySelectorAll('.score-chart').forEach(function(chart){
        var section = chart.closest('.subsection');
        var table = section.querySelector('table');
      if (!table) { chart.remove(); return; }
        var bars = chart.querySelector('.score-bars');
        var scale = chart.querySelector('.score-chart-scale');
        var legend = chart.querySelector('.legend');
        var buttons = chart.querySelectorAll('[data-chart-metric]');

        function render(metric){
            var btn = chart.querySelector('[data-chart-metric="' + metric + '"]');
            var asc = btn.dataset.dir === 'asc', dec = Number(btn.dataset.decimals || 3);
            var unit = btn.dataset.unit || '';
            var rows = [];
            table.querySelectorAll('tbody tr').forEach(function(row){
                if(row.style.display === 'none' || getComputedStyle(row).display === 'none') return;
                var cell = row.querySelector('[data-metric="' + metric + '"]');
                if(!cell || !cell.dataset.sort) return;
                rows.push({
                    name: row.cells[0].dataset.name || row.cells[0].textContent.trim(),
                    modelId: row.cells[0].dataset.model || '',
                    value: Number(cell.dataset.sort),
                    flagged: row.classList.contains('flagged'),
                    hosted: (row.closest('[data-src]') || row).dataset.src === 'hosted'
                });
            });
            rows.sort(function(a, b){ return asc ? a.value - b.value : b.value - a.value; });
            rows = rows.slice(0, limit);
            bars.replaceChildren();
            if(!rows.length){
                var empty = document.createElement('div');
                empty.className = 'muted';
                empty.textContent = 'No scored models match the current filter.';
                bars.appendChild(empty);
                scale.textContent = '';
                legend.hidden = true;
                return;
            }
            var domain = metricDomains[metric] ||
                {min: 0, max: Math.max.apply(null, rows.map(function(r){ return r.value; }))};
            var mixed = rows.some(function(r){ return r.hosted; }) &&
                rows.some(function(r){ return !r.hosted; });
            legend.hidden = !mixed;
            scale.textContent = asc ? (btn.textContent.replace(/ [↑↓]$/, '') + ': shorter bar is better')
                : metric.toUpperCase() + ' scale: ' + +domain.min.toFixed(dec) + '–'
                  + +domain.max.toFixed(dec) + unit;
            rows.forEach(function(row){
                var item = document.createElement('div');
                item.className = 'score-bar-row' + (row.flagged ? ' flagged' : '')
                    + (row.hosted ? ' hosted' : '');
                item.setAttribute('role', 'img');
                item.setAttribute('aria-label', row.name + (row.modelId ? ' (' + row.modelId + ')' : '') + ': ' + metric.toUpperCase() + ' '
                    + row.value.toFixed(dec) + unit + (row.hosted ? '; hosted API' : '') + (row.flagged ? '; high WER warning' : ''));
                var name = document.createElement('span');
                name.className = 'score-bar-name';
                var full = row.name + (row.modelId ? ' · ' + row.modelId : '');
                name.title = full;
                name.textContent = row.name;
                if (row.modelId) {  // hosted: the model id called, on its own muted line
                    var mid = document.createElement('span');
                    mid.className = 'score-bar-id';
                    mid.textContent = row.modelId;
                    name.appendChild(mid);
                }
                var track = document.createElement('span');
                track.className = 'score-bar-track';
                var fill = document.createElement('span');
                fill.className = 'score-bar-fill';
                var span = domain.max - domain.min;
                fill.style.width = (span > 0 ? Math.max(0, Math.min(100,
                    (row.value - domain.min) / span * 100)) : 0) + '%';
                track.appendChild(fill);
                var value = document.createElement('span');
                value.className = 'score-bar-value';
                value.textContent = row.value.toFixed(dec) + unit;
                item.append(name, track, value);
                bars.appendChild(item);
            });
        }

        buttons.forEach(function(button){
            button.addEventListener('click', function(){
                pickOne(buttons, button);
                render(button.dataset.chartMetric);
            });
        });
        var active = chart.querySelector('[data-chart-metric].active');
        render(active.dataset.chartMetric);
        var filter = document.getElementById('filter');
        if(filter) filter.addEventListener('input', function(){ render(activeMetric()); });
        var reset = document.getElementById('reset-sort');
        if(reset) reset.addEventListener('click', function(){
            setTimeout(function(){ render(activeMetric()); }, 0);
        });
        document.addEventListener('score-rows-changed', function(){ render(activeMetric()); });
        function activeMetric(){ return chart.querySelector('[data-chart-metric].active').dataset.chartMetric; }
      });
})();
</script>'''


def score_chart(metrics, label="Top 15"):
    """metrics: (key, label) or (key, label, opts) with opts dir="asc" (lower is better),
    decimals, unit."""
    buttons = []
    for i, m in enumerate(metrics):
        key, text, opts = (m + ({},))[:3]
        extra = "".join(f' data-{k}="{escape(str(v))}"' for k, v in opts.items())
        buttons.append(f'<button type="button" data-chart-metric="{escape(key)}"{extra} '
                       f'aria-pressed="{"false" if i else "true"}"'
                       f'{"" if i else " class=active"}>{escape(text)}</button>')
    return ('<div class="score-chart"><div class="score-chart-head">'
            f'<h3>{escape(label)}</h3>'
            f'<div class="seg" role="group" aria-label="Metric">{"".join(buttons)}</div>'
            '<span class="legend" hidden><span><i class="key"></i>Local</span>'
            '<span><i class="key hosted"></i>Hosted API</span></span></div>'
            '<div class="score-bars"></div><div class="score-chart-scale"></div></div>')


def _default_board_models():
    """Local models on the Default voice board."""
    return set().union(*(_ok_models(n) for n in LISTEN_DEFAULT_DIRS)) - NO_PRESET_VOICE


def _hosted_default_scores():
    """{slug: aggregate incl. NAQ} for the paid APIs on the Default voice board (Tym, 2026-11-02).
    Same prompts and scorers as the local models, so the scores compare. Cloning stays
    local-only: hosted vendors clone a different reference voice, so their SIM does not.
    Board vendors only (a scored test dir never leaks)."""
    from scripts.hosted.catalog import CATALOG, score_aggregates
    naq = _hosted_naq("default")
    return {slug: {**agg, "naq": naq.get(slug)}
            for slug, agg in score_aggregates(HOSTED_SCORES_CSV, "default").items()
            if slug in CATALOG}


def frontier_points():
    """(points, names without both scores) for the homepage chart: the same aggregates as the
    Scores page's Default voice board, local and hosted, plus what the detail panel shows."""
    from scripts.hosted.catalog import CATALOG, model_shown
    points, missing = [], []

    def add(slug, src, name, agg, **extra):
        if agg["naq"] is None or agg["wer"] is None:
            missing.append(name)
            return
        flags = agg["health_flags"] if src == "local" else agg["flags"]
        points.append({"id": f"{src}:{slug}", "src": src, "name": name,
                       "naq": round(agg["naq"], 4), "wer": round(agg["wer"] * 100, 4),
                       "utmos": agg["utmos"], "health": ", ".join(sorted({f for _p, f in flags})),
                       **extra})

    look = _read_scores_csv()
    prompt_ids = _all_prompt_ids(LISTEN_DEFAULT_DIRS)
    for m in sorted(_default_board_models()):
        agg = _model_scores(m, prompt_ids, LISTEN_DEFAULT_DIRS, look, check_naq=True)
        clip = next((c for pid in NAQ_PROMPTS if (c := _pick_clip(LISTEN_DEFAULT_DIRS, m, pid))), None)
        add(m, "local", _audio_name(m, agg["sources"]), agg, url=MODEL_URL.get(m),
            size=MODEL_SIZE.get(m), license=MODEL_LICENSE.get(m),
            clip=clip[0] if clip else None, listen=f"listen.html#m-{m}")
    for slug, agg in sorted(_hosted_default_scores().items()):
        name, price, note = CATALOG[slug]
        # A dash or "token" is not a price per character, so only the note is shown.
        per = f"{price} per 1M characters" if any(c.isdigit() for c in price) else ""
        clip = next((path for pid in PROMPT_INFO
                     for _, path in _hosted_takes(slug, "default", pid)), None)
        add(slug, "hosted", name, agg, model=model_shown(slug),
            price="; ".join(x for x in (per, note) if x),
            clip=clip, listen=f"listen.html#m-api-{slug}" if clip else "hosted.html#default")
    return points, missing


def build_scores():
    """Build scores.html — objective metric leaderboard with a Default/Cloning
    toggle. Charts show UTMOS for Default and SIM+UTMOS for Cloning; WER remains
    a failure detector in the tables. Reuses _pick_clip so each score matches the
    clip shown on Listen."""
    look = _read_scores_csv()
    raw_default = set().union(*(_ok_models(n) for n in LISTEN_DEFAULT_DIRS)) if LISTEN_DEFAULT_DIRS else set()
    raw_cloning = set().union(*(_ok_models(n) for n in LISTEN_CLONING_DIRS)) if LISTEN_CLONING_DIRS else set()
    default_models = _default_board_models()
    cloning_models = raw_cloning | (NO_PRESET_VOICE & (raw_default | raw_cloning))

    default_cols = [("naq", "NAQ", True), ("utmos", "UTMOS", True), ("wer", "WER", False)]
    cloning_cols = [("sim", "SIM", True), ("utmos", "UTMOS", True), ("wer", "WER", False)]

    from scripts.hosted.catalog import CATALOG, model_shown, model_title
    hosted = {(CATALOG[slug][0], model_shown(slug), model_title(slug)): agg
              for slug, agg in _hosted_default_scores().items()}
    default_tbl = _scores_table(default_models, LISTEN_DEFAULT_DIRS, look, default_cols,
                                hosted=hosted)
    # Cloning board: like build_listen, a NO_PRESET_VOICE model benched only in
    # default mode cloned the reference there, so fall back to its default-dir clip
    # (SIM will be blank for it since that clip was scored in default mode).
    cloning_tbl = _scores_table(cloning_models, LISTEN_CLONING_DIRS, look, cloning_cols,
                                fallback_dirs=LISTEN_DEFAULT_DIRS, fallback_models=NO_PRESET_VOICE)

    source_script = (
        '<script>(function(){var sec=document.querySelector(\'.subsection[data-mode="default"]\');'
        'if(!sec)return;var bs=sec.querySelectorAll("[data-source-pick]");'
        'bs.forEach(function(b){b.addEventListener("click",function(){'
        'pickOne(bs,b);'
        'sec.dataset.source=b.dataset.sourcePick;'
        'document.dispatchEvent(new Event("score-rows-changed"));});});})();</script>')
    source_switch = (
        '<div class="pickers source-switch">'
        + _picker("Show", "source-pick", [
            ("local", '<i class="key"></i>Local'), ("hosted", '<i class="key hosted"></i>Hosted APIs'),
            ("both", "Both")])
        + '<a href="hosted.html">Hosted speed, price and cloning</a></div>')
    # The switch only appears when both kinds of row exist; otherwise every row shows.
    has_local, has_hosted = 'data-src="local"' in default_tbl, 'data-src="hosted"' in default_tbl
    if not (has_local and has_hosted):
        source_switch = source_script = source_attr = ""
    else:
        source_attr = ' data-source="local"'
    default_chart = score_chart([("naq", "NAQ ↑", {"decimals": 1}), ("utmos", "UTMOS ↑")]) if "<table" in default_tbl else ""
    cloning_chart = score_chart([("sim", "SIM ↑"), ("utmos", "UTMOS ↑")]) if "<table" in cloning_tbl else ""
    foot = (
        '<div class="page-foot">The prompt set is small (WER is a '
        'failure-detector, not a fine ranking). Checkpoints: UTMOS '
        '<code>utmos22_strong</code> (SpeechMOS), SIM canonical UniSpeech-SAT '
        '<code>wavlm_large_finetune</code>, WER Whisper-large-v3. Method follows '
        '<a href="https://github.com/BytedanceSpeech/seed-tts-eval">seed-tts-eval</a>. '
        'Human votes are the preference ground truth; these are objective backstops.</div>')

    out = ['<!doctype html>',
           '<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
           '<title>tts-bench — Scores</title>',
           FAVICON_LINK, STYLE,
           '</head><body>', _site_top("scores", "Scores"), _SCORES_GUIDE,
           f'<div class="pickers">{_mode_picker()}</div>',
           f'<div class="subsection" data-mode="default"{source_attr}>'
           f'<h3 class="sub-head">Default voice '
           f'<span class="muted">· naturalness + intelligibility</span></h3>'
           f'{source_switch}{default_chart}{default_tbl}</div>',
           f'<div class="subsection cloning" data-mode="cloning" style="display:none">'
           f'<h3 class="sub-head">Cloning <span class="muted">· fidelity + naturalness + '
           f'intelligibility</span></h3>{cloning_chart}{cloning_tbl}</div>',
           foot,
           # colIdx 3 = first metric column (after Model/Size/Released): NAQ on
           # the default board, SIM on the cloning board — keep the metric-led sort.
           '<script>window.__defaultSort = {colIdx: 3, dir: -1};</script>',
           SCRIPT, _MODE_TAB_SCRIPT, SCORE_CHART_SCRIPT, source_script, '</body></html>']
    (WORKTREE / "scores.html").write_text("\n".join(out), encoding="utf-8")


def _langs_num(m):
    """Sort key for the Languages column: 0 = English-only, else the language
    count (parsed from "(31)"/"(600+)"), token count for "(zh+en)", or 1 for a
    bare ✓ with unstated count."""
    cell = MODEL_LANGS.get(m, "")
    if not cell.startswith("✓"):
        return 0
    inside = cell[cell.find("(") + 1:cell.find(")")] if "(" in cell else ""
    digits = "".join(c for c in inside if c.isdigit())
    if digits:
        return int(digits)
    if "+" in inside:
        return inside.count("+") + 1
    return 1


_CAPS_GUIDE = guide(
    'Every tracked model and what it can do. The '
    'capability toggles <strong>combine</strong> — check two and you see only models '
    'with both; the search box filters by name; click any column header to sort. '
    '<strong>Cross-lingual clone</strong> = clones a voice from a reference in one '
    'language and speaks a <em>different</em> one in that same voice (verified '
    'per-model from each model card/paper). The License column shows the exact '
    'license; the <em>commercial</em> toggle is a coarse "no NC / research-only '
    'clause" filter — check the license before relying on it.'
)

_CAPS_SCRIPT = '''<script>
(function(){
  var chips = Array.prototype.slice.call(document.querySelectorAll('.chip input'));
  var nameInput = document.getElementById('filter');
  var rows = Array.prototype.slice.call(document.querySelectorAll('#caps-table tbody tr'));
  function apply(){
    var q = ((nameInput && nameInput.value) || '').toLowerCase().trim();
    var active = chips.filter(function(c){ return c.checked; })
                      .map(function(c){ return c.getAttribute('data-cap'); });
    rows.forEach(function(r){
      var nameHit = !q || r.textContent.toLowerCase().indexOf(q) !== -1;
      var capHit = active.every(function(cap){ return r.getAttribute('data-' + cap) === '1'; });
      r.style.display = (nameHit && capHit) ? '' : 'none';
    });
  }
  // Registered AFTER the shared SCRIPT, so on a name-filter input this runs last
  // and is the final authority on row visibility (name AND active chips).
  chips.forEach(function(c){ c.addEventListener('change', apply); });
  if(nameInput) nameInput.addEventListener('input', apply);
  var reset = document.getElementById('reset-sort');
  if(reset) reset.addEventListener('click', function(){
    chips.forEach(function(c){ c.checked = false; });
    setTimeout(apply, 0);
  });
  apply();
})();
</script>'''


def build_capabilities():
    """Build capabilities.html — one sortable capability matrix over every tracked
    model, with toggle-chip filters (clone/preset/multilingual/cross-lingual/
    expressive/commercial/CPU) that AND together on top of the shared name filter."""
    raw_default = set().union(*(_ok_models(n) for n in LISTEN_DEFAULT_DIRS)) if LISTEN_DEFAULT_DIRS else set()
    raw_cloning = set().union(*(_ok_models(n) for n in LISTEN_CLONING_DIRS)) if LISTEN_CLONING_DIRS else set()
    models = sorted(raw_default | raw_cloning, key=lambda m: _display_name(m).lower())

    def yn(b):
        return '<span class="yes">✓</span>' if b else '<span class="muted">—</span>'

    def _row(m):
        clone = MODEL_KIND.get(m) == "cloning"
        preset = MODEL_KIND.get(m) == "predefined" or m in _PRESET_AND_CLONE
        multi = _is_multilingual(m)
        xling = _is_crosslingual(m)
        expr = MODEL_EXPRESSIVE.get(m, "—")
        has_expr = expr not in ("", "—")
        comm = _is_commercial(m)
        cpu = m in _CPU_OK
        typ = "both" if (clone and preset) else ("clone" if clone else "preset")
        url = MODEL_URL.get(m)
        name = escape(_display_name(m))
        name_cell = (f'<a href="{escape(url)}" target="_blank" rel="noopener">{name}</a>'
                     if url else name)
        # Cross-lingual is only meaningful for cloners; preset models show n/a and
        # sort to the bottom (data-sort -1 < the 0/1 cloners use).
        xling_cell = (f'<td class="num" data-sort="{1 if xling else 0}">{yn(xling)}</td>'
                      if clone else '<td class="num muted" data-sort="-1">n/a</td>')
        return (
            f'<tr data-clone="{1 if clone else 0}" data-preset="{1 if preset else 0}" '
            f'data-multi="{1 if multi else 0}" data-xling="{1 if xling else 0}" '
            f'data-expr="{1 if has_expr else 0}" data-comm="{1 if comm else 0}" '
            f'data-cpu="{1 if cpu else 0}">'
            f'<td>{name_cell}</td>'
            f'{_size_td(m, cls="num")}'
            f'{_release_td(m)}'
            f'<td>{typ}</td>'
            f'<td data-sort="{_langs_num(m)}">{escape(MODEL_LANGS.get(m, "—"))}</td>'
            f'{xling_cell}'
            f'<td data-sort="{1 if has_expr else 0}">{escape(expr)}</td>'
            f'<td class="num"{_ds(_sr_hz(m))}>{escape(MODEL_SR.get(m, "—"))}</td>'
            f'<td>{escape(MODEL_LICENSE.get(m, "—"))}</td>'
            f'<td class="num" data-sort="{1 if cpu else 0}">{yn(cpu)}</td>'
            '</tr>'
        )

    head = ('<th>Model</th><th class="num">Params</th><th>Released</th><th>Type</th>'
            '<th>Languages</th><th class="num">Cross-lingual</th><th>Expressive</th>'
            '<th class="num">Sample rate</th><th>License</th><th class="num">CPU</th>')
    table = (f'<table id="caps-table"><thead><tr>{head}</tr></thead><tbody>'
             + "".join(_row(m) for m in models) + '</tbody></table>')

    chips = [("clone", "clones"), ("preset", "presets"), ("multi", "multilingual"),
             ("xling", "cross-lingual clone"), ("expr", "expressive"),
             ("comm", "commercial license"), ("cpu", "runs on CPU")]
    chip_html = "".join(
        f'<label class="chip"><input type="checkbox" data-cap="{c}"> {l}</label>'
        for c, l in chips)

    out = ['<!doctype html>', '<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
           '<title>tts-bench — Capabilities</title>',
           FAVICON_LINK, STYLE, '</head><body>',
           _site_top("capabilities", "Capabilities", sub=f"{len(models)} models"),
           _CAPS_GUIDE,
           f'<div class="chips">{chip_html}</div>',
           table, SCRIPT, _CAPS_SCRIPT, '</body></html>']
    (WORKTREE / "capabilities.html").write_text("\n".join(out), encoding="utf-8")


def build_landing():
    """Build index.html: the Pareto chart, then one line per page."""
    _copy_branding_assets()
    all_dirs = [n for (_r, dn, cn) in SPEED_RIGS for n in (dn, cn)]
    n_models = len(set().union(*(_ok_models(n) for n in all_dirs)))
    points, missing = frontier_points()
    n_hosted = sum(p["src"] == "hosted" for p in points)
    links = (
        ("listen", "Listen", "local models and hosted APIs on the same prompts"),
        ("scores", "Scores", "naturalness, word errors, cloning similarity"),
        ("speed", "Speed", "first audio, realtime factor and memory on each rig"),
        ("hosted", "Hosted APIs", "API latency, price and cloning details"),
        ("capabilities", "Capabilities", "languages, licenses, cloning, CPU support"),
        ("https://5uck1ess-tts-arena.hf.space", "Vote ↗", "pick the better of two unnamed clips"),
    )
    items = "".join(
        f'<li><a href="{h if h.startswith("http") else h + ".html"}"'
        f'{" target=_blank rel=noopener" if h.startswith("http") else ""}>{t}</a>: {d}</li>'
        for h, t, d in links)
    out = ['<!doctype html>',
           '<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
           '<title>tts-bench: text-to-speech models compared</title>',
           '<meta name="description" content="Local and hosted text-to-speech models compared on '
           'naturalness, accuracy and speed, with audio for every model.">',
           FAVICON_LINK, STYLE, pareto.STYLE,
           '</head><body>',
           _site_top("index", "Naturalness vs. word error rate",
                     sub="Default voices. Upper left is better.", tools=False),
           pareto.render(points, missing),
           f'<ul class="home-links">{items}</ul>',
           f'<div class="page-foot">{n_models} local models and {n_hosted} scored hosted APIs · '
           '<a href="archive.html">Per-rig reports</a> · '
           '<a href="https://github.com/5uck1ess/tts-bench/blob/master/docs/methodology.md">Methodology</a> · '
           '<a href="https://github.com/5uck1ess/tts-bench">GitHub</a></div>',
           '</body></html>']
    (WORKTREE / "index.html").write_text("\n".join(out), encoding="utf-8")


def build_archive_index():
    """Build archive.html — the full per-rig report table (deep speed/samples pages
    for each canonical run). Linked from the landing footer; preserves every run."""
    runs = []
    for d in sorted(WORKTREE.iterdir(), reverse=True):
        if not d.is_dir() or d.name.startswith("."):
            continue
        csv_path = d / "results.csv"
        if not _is_bench_csv(csv_path):
            continue
        try:
            rows = _read_csv(csv_path)
        except Exception:
            continue
        if not rows:
            continue
        meta = _read_meta(d)
        runs.append({
            "name": d.name,
            "models": sorted({r["model"] for r in rows}),
            "devices": sorted({r["device"] for r in rows}),
            "prompts": _sort_prompt_ids({r["prompt_id"] for r in rows}),
            "rows": len(rows),
            "ok": sum(1 for r in rows if r["ok"]),
            "has_index": (d / "index.html").exists(),
            "rig": (meta or {}).get("rig"),
            "rig_full": _rig_summary(meta),
            "label": (meta or {}).get("label"),
        })

    out = ['<!doctype html>',
           '<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
           '<title>tts-bench — Archive</title>',
           FAVICON_LINK,
           STYLE, '</head><body>',
           _site_top("archive", "Archive", sub=f"{len(runs)} per-rig reports"),
           '<div class="meta">The full per-rig run reports behind the consolidated '
           '<a href="listen.html">Listen</a> / <a href="speed.html">Speed</a> pages. '
           'Each row is one rig × voice-mode, with its own speed table and by-prompt '
           'samples gallery.</div>',
           '<table><thead><tr>']
    for col in ("Run", "Label", "Rig", "Models", "Devices", "Prompts", "Rows", "OK", "Report"):
        out.append(f'<th{" class=num" if col in ("Prompts", "Rows", "OK") else ""}>{col}</th>')
    out.append('</tr></thead><tbody>')

    for r in runs:
        models = (", ".join(r["models"])
                  if len(r["models"]) <= 5
                  else f"{len(r['models'])} models")
        rig_cell = (f'<code title="{escape(r["rig_full"])}">{escape(r["rig"])}</code>'
                    if r["rig"] else '<span class="muted">—</span>')
        label_cell = (escape(display_ref(r["label"]))
                      if r["label"]
                      else '<span class="muted">—</span>')
        out.append('<tr>')
        if r.get("has_index"):
            out.append(f"<td><a href='{escape(r['name'])}/index.html'>{escape(r['name'])}</a></td>")
        else:
            out.append(f"<td><a href='{escape(r['name'])}/report.html'>{escape(r['name'])}</a></td>")
        out.append(f"<td>{label_cell}</td>")
        out.append(f"<td>{rig_cell}</td>")
        out.append(f"<td{_ds(len(r['models']))}>{escape(models)}</td>")
        out.append(f"<td>{escape(', '.join(r['devices']))}</td>")
        out.append(f"<td class='num'{_ds(len(r['prompts']))}>{len(r['prompts'])}</td>")
        out.append(f"<td class='num'{_ds(r['rows'])}>{r['rows']}</td>")
        out.append(f"<td class='num'{_ds(r['ok'])}>{r['ok']}/{r['rows']}</td>")
        if r.get("has_index"):
            parts = [f'<a href="{escape(r["name"])}/speed.html">speed</a>']
            parts.append(f'<a href="{escape(r["name"])}/samples.html">samples</a>')
            out.append(f'<td>{" · ".join(parts)}</td>')
        else:
            out.append(f'<td><a href="{escape(r["name"])}/report.html">view (legacy)</a></td>')
        out.append('</tr>')

    out.append('</tbody></table>')
    out.append(SCRIPT)
    out.append('</body></html>')

    (WORKTREE / "archive.html").write_text("\n".join(out), encoding="utf-8")


def build_hosted():
    """Build hosted.html (docs/hosted.md) — skipped when there are no hosted clips."""
    # Needs the sweep's sidecars, which live only on the Windows collector (hosted/ is gitignored);
    # elsewhere the published hosted.html is left as it is.
    if not list((REPO / "hosted").glob("*/default/p1_t1.json")):
        return
    try:
        from scripts.hosted import page
    except ImportError as e:  # hosted venv deps (websockets) absent on this machine
        print(f"  skip hosted.html: {e}")
        return
    head = "\n".join(['<!doctype html>', '<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
                      '<title>tts-bench — Hosted APIs</title>', FAVICON_LINK, STYLE,
                      '</head><body>', _site_top("hosted", "Hosted APIs")])
    page.build(WORKTREE, head, SCRIPT + SCORE_CHART_SCRIPT + "\n</body></html>")


def build_top_level():
    """Regenerate every top-level landing page from the canonical dirs in the worktree."""
    _copy_branding_assets()
    build_hosted()  # Stage API samples before building the shared gallery.
    build_listen()
    build_speed_hub()
    build_scores()
    build_capabilities()
    build_archive_index()
    build_landing()  # last: counts depend on the dirs, not the other pages


def _pages_url():
    try:
        remote = _git("config", "--get", "remote.origin.url")
    except SystemExit:
        return None
    s = remote.rstrip("/").removesuffix(".git").replace("git@github.com:", "github.com/")
    if s.startswith("https://"):
        s = s[len("https://"):]
    parts = s.split("/")
    if len(parts) < 3 or "github.com" not in parts[0]:
        return None
    return f"https://{parts[1]}.github.io/{parts[2]}/"


def list_published():
    if not WORKTREE.exists():
        print("No _gh-pages/ worktree yet — nothing has been published.")
        return
    runs = sorted(
        [d.name for d in WORKTREE.iterdir()
         if d.is_dir() and not d.name.startswith(".") and (d / "index.html").exists()],
        reverse=True,
    )
    if not runs:
        print("No published runs.")
        return
    print(f"{len(runs)} published run(s):")
    for name in runs:
        print(f"  {name}")
    url = _pages_url()
    if url:
        print(f"\nIndex (once Pages is enabled): {url}")


def _publish_csv(src: Path, dest_dir: Path) -> None:
    """Copy results.csv to the published dir, always dropping any NAQ columns.
    NAQ is private lab-only R&D (possible paper), so the public CSV must never
    carry a 'naq*' column. New runs already have none, but older canonical CSVs
    still do — so the scrub stays here at the copy boundary as a safety net.
    The local results.csv is left intact."""
    with src.open(newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    if not rows:
        shutil.copy2(src, dest_dir / src.name)
        return
    keep = [i for i, col in enumerate(rows[0]) if "naq" not in col.lower()]
    with (dest_dir / src.name).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        for row in rows:
            w.writerow([row[i] for i in keep if i < len(row)])


def publish(run_dir: Path, no_push: bool = False) -> None:
    if not run_dir.exists():
        raise SystemExit(f"Not found: {run_dir}")
    if not (run_dir / "results.csv").exists():
        raise SystemExit(f"No results.csv in {run_dir}")

    meta_src = run_dir / "meta.json"

    # Cloning runs: stage the reference clip into the run dir as `_reference.wav`
    # BEFORE building, so build_report's samples page can embed a "voice we
    # cloned" player (its render checks run_dir/_reference.wav). meta.json stores
    # only the basename (bench.py: Path(reference).name) and clips live in
    # reference/, so check there too — not just REPO.
    if meta_src.exists():
        try:
            meta_data = json.loads(meta_src.read_text(encoding="utf-8"))
        except Exception:
            meta_data = {}
        ref_rel = meta_data.get("reference")
        if ref_rel:
            p = Path(ref_rel)
            candidates = ([p] if p.is_absolute()
                          else [REPO / ref_rel, REPO / "reference" / p.name])
            ref_path = next((c for c in candidates if c.exists()), None)
            if ref_path:
                shutil.copy2(ref_path, run_dir / "_reference.wav")

    # Always (re)build so the published HTML reflects the current CSV, reference,
    # and report.py — never ship a stale index/speed/samples page.
    build_report(run_dir)

    ensure_worktree()

    dest = WORKTREE / run_dir.name
    if dest.exists():
        print(f"Overwriting existing {dest.relative_to(REPO)}")
        shutil.rmtree(dest)
    dest.mkdir()

    html_files = ("index.html", "speed.html", "samples.html",
                  "report.html", "results.csv")
    for fname in html_files:
        src = run_dir / fname
        if src.exists():
            if fname == "results.csv":
                _publish_csv(src, dest)
            else:
                shutil.copy2(src, dest)
    if meta_src.exists():
        shutil.copy2(meta_src, dest)
    else:
        print(f"  warning: no meta.json in {run_dir.name} — "
              f"run `python bench.py --write-meta {run_dir.relative_to(REPO)}` "
              f"to tag it with this machine's rig info.")
    wavs = list(run_dir.glob("*.wav"))
    for wav in wavs:
        shutil.copy2(wav, dest)

    total_bytes = sum(p.stat().st_size for p in dest.iterdir())
    has_meta = " + meta.json" if meta_src.exists() else ""
    print(f"Copied report.html + results.csv{has_meta} + {len(wavs)} wav(s) "
          f"({total_bytes / 1024 / 1024:.1f} MB)")

    (WORKTREE / ".nojekyll").touch()
    build_top_level()
    print(f"Rebuilt landing (index/listen/speed/archive) — {_count_published()} run(s) total")

    _git("add", "-A", cwd=WORKTREE)
    if not _git("diff", "--cached", "--name-only", cwd=WORKTREE):
        print("No changes — already up to date.")
        return
    _git("commit", "-m", f"Publish bench run {run_dir.name}", cwd=WORKTREE)
    print(f"Committed to {BRANCH}.")

    if no_push:
        print(f"\n--no-push: skipping push. Push manually with:\n  "
              f"git -C {WORKTREE} push -u origin {BRANCH}")
        return

    if _branch_exists_remote(BRANCH):
        _git("push", "origin", BRANCH, cwd=WORKTREE, capture=False)
    else:
        _git("push", "-u", "origin", BRANCH, cwd=WORKTREE, capture=False)
        print("\nFirst push of gh-pages — now enable Pages in repo settings:")
        print("  Settings → Pages → Source: 'Deploy from a branch' → Branch: gh-pages / root")

    url = _pages_url()
    if url:
        print(f"\nPublished. After Pages finishes deploying (~30s):")
        print(f"  Index:  {url}")
        print(f"  Report: {url}{run_dir.name}/report.html")


def rebuild_all(no_push: bool = False) -> None:
    """Regenerate every results/<dated>/ via build_report, then republish each to gh-pages."""
    if not (REPO / "results").exists():
        raise SystemExit("No results/ dir; nothing to rebuild.")
    ensure_worktree()
    dirs = sorted(
        [d for d in (REPO / "results").iterdir()
         if d.is_dir() and _is_bench_csv(d / "results.csv")],
        reverse=True,
    )
    if not dirs:
        raise SystemExit("No results/<dated>/ subdirs with results.csv.")
    for d in dirs:
        print(f"Rebuilding {d.name}...")
        build_report(d)
        dest = WORKTREE / d.name
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir()
        for fname in ("index.html", "speed.html", "samples.html",
                      "report.html", "results.csv"):
            src = d / fname
            if src.exists():
                if fname == "results.csv":
                    _publish_csv(src, dest)
                else:
                    shutil.copy2(src, dest)
        meta_src = d / "meta.json"
        if meta_src.exists():
            shutil.copy2(meta_src, dest)
        for wav in d.glob("*.wav"):
            shutil.copy2(wav, dest)
    (WORKTREE / ".nojekyll").touch()
    build_top_level()
    print(f"Rebuilt {len(dirs)} run(s); landing updated.")

    _git("add", "-A", cwd=WORKTREE)
    if not _git("diff", "--cached", "--name-only", cwd=WORKTREE):
        print("No changes — already up to date.")
        return
    _git("commit", "-m", "Rebuild gh-pages with three-lens layout", cwd=WORKTREE)
    print("Committed to gh-pages.")
    if no_push:
        print(f"--no-push: skipping push. Push manually with:\n  "
              f"git -C {WORKTREE} push origin {BRANCH}")
        return
    if _branch_exists_remote(BRANCH):
        _git("push", "origin", BRANCH, cwd=WORKTREE, capture=False)
    else:
        _git("push", "-u", "origin", BRANCH, cwd=WORKTREE, capture=False)


def main() -> int:
    global WORKTREE
    p = argparse.ArgumentParser(
        description="Publish a bench run to gh-pages for GitHub Pages hosting.")
    p.add_argument("run_dir", nargs="?", help="results/<date> dir to publish.")
    p.add_argument("--no-push", action="store_true",
                   help="Commit to gh-pages but don't push to origin.")
    p.add_argument("--list", action="store_true",
                   help="List runs already published to gh-pages and exit.")
    p.add_argument("--rebuild-all", action="store_true",
                   help="Regenerate every results/<dated>/ and republish to gh-pages.")
    p.add_argument("--rebuild-pages", action="store_true",
                   help="Regenerate only the top-level landing pages (index/listen/speed/"
                        "archive) from the canonical dirs already in the worktree. "
                        "No new run copied, no commit, no push — for local preview.")
    p.add_argument("--pages-dir", type=Path, metavar="DIR",
                   help="With --rebuild-pages: write to this existing copy of the gh-pages tree "
                        "instead of _gh-pages/, without touching git.")
    args = p.parse_args()

    if args.pages_dir and not args.rebuild_pages:
        p.error("--pages-dir only works with --rebuild-pages.")

    if args.rebuild_pages:
        if args.pages_dir:
            if not args.pages_dir.is_dir():
                p.error(f"--pages-dir not found: {args.pages_dir}")
            WORKTREE = args.pages_dir.resolve()
        else:
            ensure_worktree()
        build_top_level()
        print(f"Rebuilt landing pages in {WORKTREE}: "
              f"index.html · listen.html · speed.html · archive.html (not committed).")
        return 0

    if args.rebuild_all:
        rebuild_all(no_push=args.no_push)
        return 0

    if args.list:
        list_published()
        return 0

    if not args.run_dir:
        p.error("Provide a run dir (e.g. results/2026-05-23_2203) or --list.")

    run_dir = Path(args.run_dir)
    if not run_dir.is_absolute():
        run_dir = REPO / args.run_dir
    publish(run_dir, no_push=args.no_push)
    return 0


if __name__ == "__main__":
    sys.exit(main())
