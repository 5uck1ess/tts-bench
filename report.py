"""Generate a self-contained HTML report from a bench.py results directory.

Shows TTFA cold/warm + RTFx cold/warm per (model, device, prompt), with an
inline <audio> player for the cold run of each cell so you can click-play
each wav in the browser without leaving the page.

Features:
- dark/light theme toggle (persisted to localStorage)
- sortable columns (click any header — cycles asc / desc / unsorted)
- live text filter across all visible rows

All inline — no external CSS, JS, or fonts; works offline.

Also builds results/index.html — a top-level page listing every dated run.

Usage:
    python report.py results/2026-05-23_1409              # one report
    python report.py results/2026-05-23_1409 --open       # ... and open it
    python report.py --index                              # results/index.html only
    python report.py --all                                # regenerate everything
"""

import argparse
import csv
import hashlib
import json
import re
import sys
import webbrowser
from collections import defaultdict
from html import escape
from pathlib import Path

# Public pages show the house cloning reference under a neutral name. The file keeps
# its on-disk name (runners, harness and scoring all point at that path); only the
# text a visitor reads goes through display_ref().
HOUSE_REF_LABEL = "House reference"
_HOUSE_REF_RE = re.compile(r"(?:reference/)?chris_hemsworth(?:_15s)?(?:\.wav)?", re.I)


def display_ref(text):
    """Replace house-reference filenames/paths in page text with HOUSE_REF_LABEL."""
    return _HOUSE_REF_RE.sub(HOUSE_REF_LABEL, text) if text else text


REPO = Path(__file__).parent
RESULTS = REPO / "results"

# NAQ left the harness — it's now private lab-only R&D (see naq_lab/, gitignored).
# The bench no longer computes it and results.csv carries no naq columns, so the
# report has no quality lens / NAQ column. All NAQ scoring happens post-hoc in
# naq_lab over the saved wavs.

try:
    from bench import PROMPTS as _BENCH_PROMPTS
    PROMPT_INFO = {str(pid): (lang, text) for pid, lang, text in _BENCH_PROMPTS}
except Exception:
    PROMPT_INFO = {}


STYLE = """<style>
  :root {
    color-scheme: dark light;
    --bg: #1a1a1a;
    --panel: #242424;
    --text: #e0e0e0;
    --muted: #888;
    --accent: #6cf;
    --num: #cfc;
    --fail: #f88;
    --border: #333;
    --row-hover: #2a2a2a;
    --th-bg: #2c2c2c;
    --th-hover: #353535;
    --input-bg: #2a2a2a;
    --input-border: #444;
    --controls-border: #2a2a2a;
    --dev-cpu: #ddd;
    --dev-cuda: #9cf;
    --dev-mps: #fc9;
    --lang: #6cf;
    --prompt-text: #9c9;
    --code-bg: #2a2a2a;
  }
  [data-theme="light"] {
    color-scheme: light;
    --bg: #f7f8fa;
    --panel: #ffffff;
    --text: #1a1d22;
    --muted: #6b7280;
    --accent: #1a73e8;
    --num: #137333;
    --fail: #c5221f;
    --border: #e2e6eb;
    --row-hover: #f0f4f8;
    --th-bg: #eef1f4;
    --th-hover: #e2e6eb;
    --input-bg: #ffffff;
    --input-border: #cdd3da;
    --controls-border: #e2e6eb;
    --dev-cpu: #555;
    --dev-cuda: #1a73e8;
    --dev-mps: #c2410c;
    --lang: #1a73e8;
    --prompt-text: #2d6a4f;
    --code-bg: #eef1f4;
  }
  * { box-sizing: border-box; }
  body { font-family: ui-monospace, "SF Mono", Menlo, Consolas, monospace;
         background: var(--bg); color: var(--text);
         margin: 0; padding: 1.5rem 2rem 3rem;
         max-width: 1400px; margin-inline: auto;
         transition: background 0.15s, color 0.15s; }
  h1, h2 { color: var(--text); margin-top: 0; }
  h1 { font-size: 1.5em; }
  h2 { font-size: 1.05em; }
  .meta { color: var(--muted); font-size: 0.88em; margin-bottom: 0.4rem; }
  .prompt { background: var(--panel); padding: 1rem 1.2rem;
            border-radius: 10px; margin-bottom: 1.4rem;
            border: 1px solid var(--border); }
  .prompt-text { color: var(--prompt-text); font-style: italic;
                 display: block; margin: 0.2rem 0 0.8rem 0; }
  .lang { color: var(--lang); font-style: normal; margin-right: 0.4rem;
          font-weight: 500; }
  table { border-collapse: collapse; width: 100%; font-size: 0.92em; }
  th, td { padding: 7px 10px; text-align: left;
           border-bottom: 1px solid var(--border); }
  th { background: var(--th-bg); color: var(--text);
       cursor: pointer; user-select: none; white-space: nowrap;
       font-weight: 600; }
  th:hover { background: var(--th-hover); }
  td.num { text-align: right; font-variant-numeric: tabular-nums;
           color: var(--num); }
  th.num { text-align: right; }
  td.fail { color: var(--fail); font-style: italic; }
  td.dev-cuda { color: var(--dev-cuda); }
  td.dev-mps  { color: var(--dev-mps); }
  td.dev-cpu  { color: var(--dev-cpu); }
  .muted { color: var(--muted); }
  audio { width: 220px; height: 30px; vertical-align: middle; }
  tr:hover td { background: var(--row-hover); }
  code { background: var(--code-bg); padding: 1px 6px; border-radius: 3px;
         font-size: 0.92em; }
  a { color: var(--accent); text-decoration: none; }
  a:hover { text-decoration: underline; }
  .nav { margin-bottom: 0.6rem; }
  .controls { position: sticky; top: 0; background: var(--bg); z-index: 10;
              padding: 0.7rem 0 0.7rem; margin-bottom: 1rem;
              display: flex; gap: 0.6rem; align-items: center; flex-wrap: wrap;
              border-bottom: 1px solid var(--controls-border); }
  .controls input { background: var(--input-bg); color: var(--text);
                    border: 1px solid var(--input-border);
                    border-radius: 6px; padding: 7px 11px; font: inherit;
                    min-width: 320px; }
  .controls input:focus { outline: none; border-color: var(--accent); }
  .controls .hint { color: var(--muted); font-size: 0.85em; }
  .controls button { background: var(--input-bg); color: var(--text);
                     border: 1px solid var(--input-border);
                     border-radius: 6px; padding: 6px 12px; font: inherit;
                     cursor: pointer; transition: border-color 0.15s; }
  .controls button:hover { border-color: var(--accent); }
  .spacer { flex: 1; }

  /* Lens picker grid */
  .lens-grid { display: grid; grid-template-columns: repeat(3, 1fr);
               gap: 1rem; margin: 1.5rem 0; }
  @media (max-width: 760px) { .lens-grid { grid-template-columns: 1fr; } }
  .lens-card { background: var(--panel); border: 1px solid var(--border);
               border-radius: 10px; padding: 1.2rem 1.4rem;
               transition: border-color 0.15s; }
  .lens-card:hover { border-color: var(--accent); }
  .lens-card a { display: block; text-decoration: none; color: var(--text); }
  .lens-card h3 { margin: 0 0 0.4rem 0; font-size: 1.1em; color: var(--accent); }
  .lens-card .desc { color: var(--muted); font-size: 0.9em; }

  /* TLDR callout used by speed.html */
  .tldr { background: var(--panel); border-left: 3px solid var(--accent);
          padding: 0.8rem 1.1rem; margin: 1rem 0 1.4rem; border-radius: 4px; }
  .tldr h2 { margin: 0 0 0.4rem 0; font-size: 1em; }
  .tldr p { margin: 0.2rem 0; color: var(--text); }
  .tldr strong { color: var(--accent); }

  /* Secondary-axis "badge" pill cells */
  td.pill { font-size: 0.82em; color: var(--muted); }
  td.pill[data-sort] { font-variant-numeric: tabular-nums; }
  td.pill a { color: inherit; }

  /* Prompt jumper for samples.html */
  .prompt-jumper { position: sticky; top: 3rem; background: var(--bg);
                   padding: 0.4rem 0; margin-bottom: 0.8rem;
                   border-bottom: 1px solid var(--border); font-size: 0.9em; }
  .prompt-jumper a { margin-right: 0.6rem; }

  /* Lens-to-lens nav tabs at top of each lens page */
  .lens-tabs { display: inline-flex; flex-wrap: wrap; gap: 0.3rem; margin-right: 0.6rem;
               align-items: center; }
  .lens-tab { display: inline-block; padding: 4px 12px; border-radius: 6px;
              border: 1px solid var(--border); color: var(--text);
              text-decoration: none; font-size: 0.92em;
              transition: border-color 0.15s, background 0.15s; }
  .lens-tab:hover { border-color: var(--accent); text-decoration: none; }
  .lens-tab.active { background: var(--accent); color: var(--bg);
                     border-color: var(--accent); }
  .lens-arrow { display: inline-block; padding: 4px 10px; border-radius: 6px;
                border: 1px solid var(--border); color: var(--muted);
                text-decoration: none; font-size: 0.92em;
                transition: border-color 0.15s, color 0.15s; }
  .lens-arrow:hover { border-color: var(--accent); color: var(--accent);
                      text-decoration: none; }
  .lens-arrow-disabled { opacity: 0.35; cursor: default;
                         border-style: dashed; }
  .lens-arrow-disabled:hover { border-color: var(--border); color: var(--muted); }

  /* "Reading this report" explainer above tables */
  .reading-guide { background: var(--panel); border-left: 3px solid var(--muted);
                   padding: 0.55rem 0.9rem; margin: 0.7rem 0 1rem;
                   border-radius: 4px; font-size: 0.88em; color: var(--text); }
  .reading-guide strong { color: var(--accent); }
  .reading-guide a { color: var(--accent); }

  /* Phones: a table wider than the screen scrolls in its own box (wrapped by SCRIPT) rather
     than widening the page; the controls bar scrolls away instead of pinning a fifth of the
     screen; 16px side gutters. */
  .table-scroll { max-width: 100%; overflow-x: auto; -webkit-overflow-scrolling: touch; }
  html { -webkit-text-size-adjust: 100%; text-size-adjust: 100%; }
  @media (max-width: 760px) {
    body { padding: 0.75rem 1rem 2.5rem; }
    .controls { position: static; gap: 0.5rem; }
    .controls input { min-width: 0; flex: 1 1 100%; }
    .controls .hint { display: none; }
    .prompt-jumper { top: 0; z-index: 5; }
    th, td { padding: 6px 8px; }
    /* The model name stays in view while a wide table scrolls sideways. */
    .table-scroll th:first-child, .table-scroll td:first-child,
    .scores-table-scroll th:first-child, .scores-table-scroll td:first-child {
      position: sticky; left: 0; z-index: 1; background: var(--bg); }
    .table-scroll th:first-child, .scores-table-scroll th:first-child {
      background: var(--th-bg); }
  }
</style>"""


CONTROLS = '''<div class="controls">
<input id="filter" type="search" placeholder="filter rows (model, device, value)…" autocomplete="off">
<button type="button" id="reset-sort">reset sort</button>
<span class="hint">click any column header to sort</span>
<span class="spacer"></span>
<button type="button" id="theme-toggle" title="Toggle theme">☾ dark</button>
</div>'''


SCRIPT = r'''<script>
(function(){
  // ---------- theme toggle ----------
  const themeBtn = document.getElementById('theme-toggle');
  function applyTheme(name) {
    document.documentElement.setAttribute('data-theme', name);
    themeBtn.textContent = name === 'light' ? '☀ light' : '☾ dark';
    try { localStorage.setItem('tts-bench-theme', name); } catch (e) {}
  }
  let stored = null;
  try { stored = localStorage.getItem('tts-bench-theme'); } catch (e) {}
  applyTheme(stored === 'light' ? 'light' : 'dark');
  themeBtn.addEventListener('click', () => {
    const cur = document.documentElement.getAttribute('data-theme') || 'dark';
    applyTheme(cur === 'dark' ? 'light' : 'dark');
  });

  // ---------- sort + filter ----------
  const tables = document.querySelectorAll('table');
  // Wide tables scroll inside their own box instead of widening the page: on a phone a
  // too-wide table makes the browser zoom the whole page out until nothing is readable.
  tables.forEach(table => {
    if (table.parentElement.closest('.table-scroll, .scores-table-scroll')) return;
    const box = document.createElement('div');
    box.className = 'table-scroll';
    table.parentNode.insertBefore(box, table);
    box.appendChild(table);
  });
  const filterInput = document.getElementById('filter');
  const resetBtn = document.getElementById('reset-sort');

  tables.forEach(table => {
    table.querySelectorAll('thead th').forEach(th => { th.dataset.label = th.textContent; });
    table.querySelectorAll('tbody tr').forEach((row, i) => { row.dataset.origIdx = String(i); });
  });

  function applyFilter() {
    const q = filterInput.value.toLowerCase().trim();
    tables.forEach(t => {
      t.querySelectorAll('tbody tr').forEach(row => {
        const text = row.textContent.toLowerCase();
        row.style.display = (!q || text.includes(q)) ? '' : 'none';
      });
    });
  }
  filterInput.addEventListener('input', applyFilter);

  function cellSortValue(row, colIdx) {
    const cell = row.children[colIdx];
    if (!cell) return Number.POSITIVE_INFINITY;
    if (cell.hasAttribute('data-sort')) {
      const raw = cell.getAttribute('data-sort');
      if (raw === '' || raw === null) return Number.POSITIVE_INFINITY;
      const v = parseFloat(raw);
      return Number.isNaN(v) ? Number.POSITIVE_INFINITY : v;
    }
    return cell.textContent.toLowerCase();
  }

  // A click sorts every table whose header at that index has the same label, so tables that
  // share a layout still sort together, but a table whose column there means something else
  // (Hosted's default vs cloning tables) is left alone.
  const states = new Map();
  tables.forEach(t => states.set(t, { col: -1, dir: 0 }));

  function renderArrows(table) {
    const st = states.get(table);
    table.querySelectorAll('thead th').forEach((th, i) => {
      const arrow = (i === st.col && st.dir !== 0) ? (st.dir === 1 ? ' ▲' : ' ▼') : '';
      th.textContent = th.dataset.label + arrow;
    });
  }

  function restoreOrder(table) {
    const tbody = table.querySelector('tbody');
    const rows = Array.from(tbody.querySelectorAll('tr'));
    rows.sort((a, b) => parseInt(a.dataset.origIdx) - parseInt(b.dataset.origIdx));
    rows.forEach(r => tbody.appendChild(r));
  }

  function sortTable(table, colIdx, explicitDir) {
    const st = states.get(table);
    if (explicitDir === 2) {
      st.col = colIdx;
      st.dir = 0;
    } else if (explicitDir === 1 || explicitDir === -1) {
      st.col = colIdx;
      st.dir = explicitDir;
    } else if (st.col === colIdx) {
      st.dir = st.dir === 1 ? -1 : (st.dir === -1 ? 0 : 1);
    } else {
      st.col = colIdx;
      st.dir = 1;
    }
    renderArrows(table);
    if (st.dir === 0) { restoreOrder(table); return; }
    const dir = st.dir;
    const tbody = table.querySelector('tbody');
    const rows = Array.from(tbody.querySelectorAll('tr'));
    rows.sort((a, b) => {
      const aSpan = a.querySelector('td[colspan]') !== null;
      const bSpan = b.querySelector('td[colspan]') !== null;
      if (aSpan !== bSpan) return aSpan ? 1 : -1;
      const av = cellSortValue(a, colIdx);
      const bv = cellSortValue(b, colIdx);
      // A missing value ("—", data-sort="") stays last in both directions.
      const aBlank = av === Number.POSITIVE_INFINITY, bBlank = bv === Number.POSITIVE_INFINITY;
      if (aBlank !== bBlank) return aBlank ? 1 : -1;
      if (av < bv) return -dir;
      if (av > bv) return dir;
      return 0;
    });
    rows.forEach(r => tbody.appendChild(r));
  }

  tables.forEach(table => {
    table.querySelectorAll('thead th').forEach((th, idx) => {
      th.addEventListener('click', () => {
        sortTable(table, idx);
        const st = states.get(table);
        tables.forEach(other => {
          if (other === table) return;
          const oth = other.querySelectorAll('thead th')[idx];
          if (oth && oth.dataset.label === th.dataset.label) sortTable(other, idx, st.dir || 2);
        });
      });
    });
  });

  resetBtn.addEventListener('click', () => {
    tables.forEach(t => {
      states.set(t, { col: -1, dir: 0 });
      renderArrows(t);
      restoreOrder(t);
    });
    filterInput.value = '';
    applyFilter();
  });

  // Page-load default sort: pages can set window.__defaultSort = {colIdx, dir}
  // (set in a tiny inline <script> earlier in the page). It applies to every table.
  if (window.__defaultSort &&
      typeof window.__defaultSort.colIdx === 'number' &&
      (window.__defaultSort.dir === 1 || window.__defaultSort.dir === -1)) {
    tables.forEach(t => sortTable(t, window.__defaultSort.colIdx, window.__defaultSort.dir));
  }
})();
</script>'''


def _fmt_ttfa(ms):
    if ms is None:
        return "—"
    if ms >= 1000:
        return f"{ms/1000:.2f}s"
    return f"{ms:.0f}ms"


def _fmt_rtf(x):
    if x is None:
        return "—"
    return f"{x:.2f}×"


def _fmt_mb(x):
    """Format MiB compactly: <1000 MB shows as 'NNN MB', >=1024 as 'X.XX GB'."""
    if x is None:
        return "—"
    if x >= 1024:
        return f"{x/1024:.2f} GB"
    return f"{x:.0f} MB"


def _humanize_error(err):
    """Turn a raw runner error into a reader-friendly reason so a failed cell
    doesn't read like a hardware fault. An OOM means the model is too big for
    this device's memory, not that the rig broke."""
    e = (err or "").strip()
    low = e.lower()
    if not e or e == "no successful run":
        return "no successful run"
    # "invalid buffer size" is how MPS reports an allocation it can't satisfy —
    # an out-of-memory by another name.
    if "outofmemory" in low or "out of memory" in low or "invalid buffer size" in low:
        if "cuda" in low or "gpu" in low:
            return "Skipped — out of GPU memory (model exceeds this GPU's VRAM)"
        return "Skipped — out of memory (model exceeds available RAM)"
    if "timeout" in low and "s" in low:
        # "timeout 600s" → 600
        import re
        m = re.search(r"timeout\s+(\d+)s", low)
        if m:
            secs = int(m.group(1))
            return f"Timed out after {secs // 60} min — model too slow at this prompt length"
        return "Timed out — model too slow at this prompt length"
    if "torchcodec" in low or "libtorchcodec" in low:
        return "Audio loader needs FFmpeg DLLs (not present on this platform)"
    if "flash_attn" in low and ("not installed" in low or "no module" in low):
        return "Needs flash_attn (no wheel for this Python/torch/OS combo)"
    if "no module named" in low and "luxtts" in low or "no module named 'zipvoice'" in low:
        return "LuxTTS install failed (piper-phonemize has no Windows wheels)"
    if "no module named" in low:
        import re
        m = re.search(r"no module named ['\"]?([^'\"\s]+)['\"]?", low)
        if m:
            return f"Missing dependency '{m.group(1)}' — install incomplete on this platform"
        return "Missing dependency — install incomplete on this platform"
    if "repo id must use alphanumeric" in low:
        return "transformers/Windows repo-id path bug (workaround pending)"
    if "mutable default" in low and "override" in low:
        return "hydra-core/omegaconf too old for Python 3.11 (deps need bump)"
    if ("typeerror" in low and "'nonetype' object cannot be interpreted as an integer" in low):
        return "Upstream config field missing — dep version mismatch"
    if "cuda error" in low or "cuda runtime" in low:
        return "CUDA runtime error — likely driver/version mismatch"
    if "cuda requested but not available" in low:
        return "CUDA not available on this rig"
    if "mps requested but not available" in low:
        return "MPS not available on this rig"
    if "cuda only" in low or "cuda-only" in low:
        return "Model is GPU-only — CPU/MPS not supported"
    if "reference" in low and ("not found" in low or "missing" in low):
        return "Reference wav missing for voice cloning"
    # Fallback: surface the first line, trimmed.
    return f"Failed: {e.splitlines()[0][:140]}"


# Display sizes for the Size column. Numbers are the model's weight count
# (params), not weights-on-disk. Hand-curated — keep in sync with README.
# Display name shown in the rendered HTML for each venv-keyed model.
# CSV column still uses the raw venv key; this is presentation-only.
# Keys not present here fall through to the raw key (Title-cased by convention).
MODEL_DISPLAY_NAMES = {
    "sesame":        "Sesame CSM-1B",
    "miso":          "Miso TTS 8B",
    "longcat_1b":    "LongCat-AudioDiT 1B",
    "longcat_3p5b":  "LongCat-AudioDiT 3.5B",
    "firered3":      "FireRedTTS3",
    "voxmel_06b":    "VoxMel 0.6B",
    "voxmel_03b":    "VoxMel 0.3B",
    "auk_base":      "AuK",
    "auk_flash":     "AuK-Flash",
    "orpheus":       "Orpheus-TTS 3B",
    "cosyvoice":     "CosyVoice 3 0.5B",
    "lfm2_audio":    "LFM2.5-Audio 1.5B",
    "lfm3_audio":    "LFM3-Audio 2B",
    "miotts_01b":    "MioTTS 0.1B",
    "miotts_06b":    "MioTTS 0.6B",
    "wavtts":        "WavTTS 0.67B",
    "voxtream3":     "VoXtream3",
    "coqui":         "Coqui XTTS-v2",
    "vibevoice":     "VibeVoice Realtime 0.5B",
    "vibevoice_15b": "VibeVoice 1.5B",
    "qwentts":       "Qwen3-TTS 1.7B Base",
    "qwentts_06b":   "Qwen3-TTS 0.6B Base",
    "qwentts_06b_custom": "Qwen3-TTS 0.6B CustomVoice",
    "qwentts_fast":  "Qwen3-TTS 1.7B (CUDA-graph)",
    "sopro":          "Sopro V2 Turbo",
    "sopro_streaming": "Sopro V2 Turbo (streaming)",
    "audio8":        "Audio8 TTS Preview 0.6B",
    "audio8_fast":   "Audio8 TTS 0.6B (compiled)",
    "audio8_01b":    "Audio8 TTS Preview 0.1B",
    "audio8_realistic": "Audio8 TTS Realistic 0.6B",
    "neutts_air":    "NeuTTS Air",
    "neutts_nano":   "NeuTTS Nano",
    "neutts_mini":   "NeuTTS Mini 1",
    "voxcpm":        "VoxCPM2 2B",
    "mars5":         "Mars5-TTS",
    "pocket":        "Pocket-TTS v4",
    "pocket_18m":    "Pocket-TTS 18M",
    "velvet_small":  "VelvetVoice Small",
    "magpie":        "Magpie-TTS",
    "indextts":      "IndexTTS-2",
    "indextts25":    "IndexTTS-2.5",
    "ming":          "Ming-3.0-TTS 0.5B",
    "ming_tiny":     "Ming-3.0-TTS tiny",
    "phonon_31m":    "Phonon 31m",
    "phonon_40m":    "Phonon 40m",
    "auroratts":     "AuroraTTS-100K",
    "tinyvoca":      "tiny-voca",
    "linnet":        "LinnetTTS",
    "flock_junco":     "Flock Speech Junco",
    "flock_goldfinch": "Flock Speech Goldfinch",
    "woof":          "Underdog Woof",
    "paradee":       "Paradee-8M v1.3",
    "pivo":          "PiVo-1.4M",
    "chotu":         "Chotu-TTS v0.3",
    "ribt":          "ribt",
    "hojo_40m":      "Hojo-TTS-Light 40M",
    "hojo_80m":      "Hojo-TTS-Light 80M",
    "f5tts":         "F5-TTS v1",
    "chatterbox":       "Chatterbox",
    "chatterbox_turbo": "Chatterbox Turbo",
    "dia":           "Dia 1.6B-0626",
    "omnivoice":     "OmniVoice",
    "reverb":        "Reverb-TTS",
    "tontaube":      "TontaubeV1.1 (int4)",
    "zipvoice":      "ZipVoice 123M",
    "piper":         "Piper",
    "kokoro":        "Kokoro",
    "kokoro_mlx":    "Kokoro (MLX)",
    "kokoro_turbo":  "Kokoro-Turbo",
    "kittentts":     "KittenTTS Nano 0.1",
    "kittentts08":   "KittenTTS Nano 0.8",
    "kittentts2":     "KittenTTS 2",
    "kittentts2_cpp": "KittenTTS 2 (C++ CPU)",
    "sanotts_amy":        "sanoTTS Amy",
    "sanotts_heart_nano": "sanoTTS Heart-Nano",
    "scyllasband":   "Scylla's Band",
    "inflect_nano":  "Inflect-Nano v2",
    "inflect_micro": "Inflect-Micro v2",
    "steertts":        "SteerTTS",
    "steertts_noflow": "SteerTTS (no refiner)",
    "vaniq":         "Vaniq-Edge",
    "supratts":      "SupraTTS 0.1 Beta",
    "soprano":       "Soprano 1.1 80M",
    "moss_tts_nano": "MOSS-TTS-Nano",
    "moss_tts":      "MOSS-TTS v1.0",
    "moss_tts_v15":  "MOSS-TTS v1.5",
    "supertonic":    "Supertonic 3",
    "luxtts":        "LuxTTS",
    "maya1":         "Maya1",
    "voxtral":       "Voxtral 4B TTS",
    "fish_15":       "Fish Speech 1.5",
    "fish_s2":       "Fish Speech S2-Pro",
    "drama3":        "Fish Audio Drama 3 (ComfyUI port)",
    "zonos":         "Zonos v0.1",
    "zonos2":        "Zonos2",
    "zonos3_mini":   "ZONOS3-Mini (ggml Q4)",
    "zonos3_small":  "ZONOS3-Small (NVFP4, RAM offload)",
    "openvoice":     "OpenVoice v2",
    "styletts2":     "StyleTTS 2",
    "vibevoice_7b":  "VibeVoice 7B",
    "metavoice":     "MetaVoice-1B",
    "step_editx":    "Step-Audio-EditX",
    "echo":          "Echo-TTS",
    "breeze_tts2":   "Breeze TTS 2",
    "miratts":       "MiraTTS",
    "outetts":       "OuteTTS 1.0 1B",
    "parler":        "Parler-TTS Mini v1",
    "melotts":       "MeloTTS",
    "higgs_v3":      "Higgs Audio v3 TTS",
    "dramabox":      "DramaBox",
    "dots_tts":      "dots.tts (soar)",
}


def _display_name(model):
    """Return display name for a model venv key; falls back to raw key."""
    return MODEL_DISPLAY_NAMES.get(model, model)


# The canonical directories at aa7ec98 predate model_versions. Match only
# the exact Pocket measurements or audio documented in docs/known-issues.md.
# Each pair is (SHA-256 prefix, version), speed first, then audio.
_POCKET_HISTORY = {
    "mac-default":        (("696fec825643c97f3b6c9185", "2.1.0"), None),
    "mac-cloning":        (("489bc698110ac2f5d1cfb8d3", "2.1.0"), None),
    "windows-default":    (("17f6a118b34ed6fe7b0ca90e", "4.0.0"), ("9fd8661b98ba7e524a0614d0", "4.0.0")),
    "windows-cloning":    (("a046f166e760e812be2a546b", "4.0.0"), ("651b86a1827bb16fc7c3ab74", "4.0.0")),
    "windows-es-default": (("6365dc2078c7fb04db7243dd", "4.0.0"), ("8c721d2fa7dfbabb41710431", "4.0.0")),
    "windows-es-cloning": (("8da218a43a5e7078ba143500", "4.0.0"), ("085a8bfa38ac2a98242d2409", "4.0.0")),
    "linux-default":      (("b02ba423f03bb8441685e6e5", "4.0.0"), ("2a8f94145b70f2d85068171a", "3.1.0")),
    "linux-cloning":      (("257d6cc5680e2fd6c123e394", "4.0.0"), ("8a94e902384dafe46280c173", "3.1.0")),
}


def _pocket_fingerprint(run_dir, kind, rows=None):
    digest = hashlib.sha256()
    if kind == "speed":
        # Ignore unrelated models, CSV line endings and row ordering.
        keys = ("prompt_id", "device", "run_index", "is_cold", "ok", "ttfa_ms",
                "gen_s", "audio_s", "peak_mem_mb", "peak_vram_mb")
        data = [tuple(r.get(k) for k in keys) for r in rows if r["model"] == "pocket"]
        digest.update(json.dumps(sorted(data, key=lambda row: row[:3])).encode())
    else:
        for wav in sorted(run_dir.glob("pocket_*_p*.wav")):
            if re.fullmatch(r"pocket_[a-z0-9]+_p\d+\.wav", wav.name):
                digest.update(wav.name.encode())
                digest.update(wav.read_bytes())
    return digest.hexdigest()[:24]


def _run_model_name(model, run_dir, meta, kind, rows=None):
    """Resolve Pocket speed and audio independently of the current catalog."""
    if model != "pocket":
        return _display_name(model)
    versions = (meta or {}).get("model_versions", {}).get(model, {})
    version = versions.get(kind)
    if kind not in versions and run_dir.name in _POCKET_HISTORY:
        speed, audio = _POCKET_HISTORY[run_dir.name]
        legacy = speed if kind == "speed" else audio
        if legacy and _pocket_fingerprint(run_dir, kind, rows) == legacy[0]:
            version = legacy[1]
    return f"Pocket-TTS v{version.removeprefix('v')}" if version else "Pocket-TTS"


MODEL_SIZE = {
    "pocket":        "100M",
    "pocket_18m":    "27.9M (15.6M LM + 2.6M dec + 9.7M enc)",  # counted from english_18m_2026-10 state_dict (27,923,058 total)
    "velvet_small":  "42.0M (27.9M Pocket-18M + 14.1M LavaSR)",  # 27,923,058 Pocket-18M + 14,071,378 LavaSR v2 (41,994,436 total)
    "neutts_air":    "748M",
    "neutts_nano":   "229M",
    "neutts_mini":   "86.6M (37.0M LM + 10.7M dec + 38.9M enc)",   # GGUF tensor counts; card's 47M leaves out the cloning encoder
    "luxtts":        "123M",
    "chatterbox":       "1.2B",
    "chatterbox_turbo": "744M",
    "f5tts":         "330M",
    "coqui":         "750M",
    "vibevoice":     "0.5B",
    "vibevoice_15b": "1.5B",
    "omnivoice":     "~1B",
    "reverb":        "297M",   # 297,234,184 over its own fp16 model.safetensors (computed; card headline agrees)
    "tontaube":      "2.90B (4 predictors; GPTQ int4)",  # base TontaubeV1.1 card: 2,899,197,954 stored params (CB0 1.85B + CB1-3); codec/VibeVoice not counted
    "zipvoice":      "123M",
    "voxcpm":        "2B",
    "magpie":        "357M",
    "qwentts":       "1.7B",
    "qwentts_06b":   "0.6B",
    "qwentts_06b_custom": "0.6B",
    "qwentts_fast":  "1.7B",
    "sopro":          "120M",
    "sopro_streaming": "120M",
    # 601,159,424 params excluding the codec, per the model card's own table.
    "audio8":        "601M",
    "audio8_fast":   "601M",
    "audio8_01b":    "170M",   # 169,779,904 over model.safetensors; ~120M codec decoder not counted
    "audio8_realistic": "601M",  # 601,159,424 over its own model.safetensors (computed, not copied)
    "indextts":      "1.5B",
    "indextts25":    "0.97B",
    "ming":          "1.48B",
    "ming_tiny":     "8.98B (MoE, 1.3B active)",
    "phonon_31m":    "41.1M (30.8M LM + Mimi)",   # counted from model.safetensors; card's "31M" excludes the codec
    "phonon_40m":    "50.5M (40.2M LM + Mimi)",   # same count; identical across the en/fr/es checkpoints
    "auroratts":     "95.6K",   # card: 95,638 inference params incl. the 145-param DSP; verified by numel at load
    "tinyvoca":      "4.5M",    # card: 4,537,291 incl. the source-filter synth; verified by numel at load
    "flock_junco":     "24.9M (11.4M acoustic + 13.5M Vocos)",   # ONNX initializers; card's "11.4M" excludes the vocoder
    "flock_goldfinch": "24.9M (11.4M acoustic + 13.5M Vocos)",
    "linnet":        "41.4M (31.5M LM + 9.9M decoder)",   # counted from the fp16 safetensors; HF repo name says "35m"
    "woof":          "38.2M (23.0M LM + 15.3M decoder)",   # card: 22.95M speech model + 15.3M Mimi-derived decoder
    "paradee":       "7.88M (4.23M text + 3.65M decoder)",   # card v1.3: same shape as v1.2
    "pivo":          "1.40M (585K acoustic + 817K vocoder)",   # card: 1,401,562 learned params incl. FARGAN-derived vocoder
    "chotu":         "806K",   # config.json v0.3.4-s15: 806,015 total params (0.99 MB int8_all ONNX); card says 792K
    "ribt":          "54M (18.65M acoustic + 21.88M flow + 13.5M vocoder)",   # card stage sizes
    "hojo_40m":      "84.5M (40.4M LM + 13.3M fine + 30.8M decoder)",   # ONNX initializers + npz token embedding
    "hojo_80m":      "167M (89.4M LM + 20.3M codec enc + 45.0M dec + 12.0M spk)",   # same method; card's "80M" excludes input embeddings
    "sesame":        "1B",
    "miso":          "8.2B",
    "longcat_1b":    "1.42B",
    "longcat_3p5b":  "3.83B",
    # Measured safetensors header sums; frozen text encoder excluded, like LongCat.
    "firered3":      "2.12B",
    "voxmel_06b":    "704M (690M model + 13.5M Vocos)",   # counted from model_L_final.pt (494M Qwen2.5 + 14.8M flow head + 181M residual tiers)
    "voxmel_03b":    "441M (428M model + 13.5M Vocos)",
    "auk_base":      "1.53B",
    "auk_flash":     "1.53B",
    "orpheus":       "3.3B",   # Llama-3.2-3B backbone + SNAC decoder
    "cosyvoice":     "0.5B",   # Fun-CosyVoice3-0.5B-2512
    "lfm2_audio":    "1.5B",   # 1.2B LFM2.5 LM + 115M FastConformer encoder
    "lfm3_audio":    "2.0B",   # HF safetensors count 2,002,332,928 (LFM3-1.7B backbone + encoder + LiquidCodec)
    "miotts_01b":    "0.1B",   # Falcon-H1-Tiny-Multilingual-100M backbone
    "miotts_06b":    "0.6B",   # Qwen3-0.6B-Base backbone
    "wavtts":        "0.67B",  # WavTTS_Large DiT (1152x28), 673M from checkpoint
    "voxtream3":     "573M (473M gen + 96M Mimi + 4.5M spk)",  # 472.70M generator + 96.15M Mimi + 4.51M ReDimNet2-B3 (~573.4M tensors)
    "mars5":         "1.2B",
    "dia":           "1.6B",
    "kokoro":        "82M",
    "kokoro_mlx":    "82M",
    "kokoro_turbo":  "79.8M (62.1M Kokoro + 17.7M complex vocoder)",  # complex weights counted once
    "kittentts":     "<100M",
    "kittentts08":   "15M",
    "kittentts2":     "1.7B",   # card; 1.58-bit ternary LM body
    "kittentts2_cpp": "1.7B",
    "piper":         "~25MB",
    "sanotts_amy":        "1.46M",
    "sanotts_heart_nano": "294K",
    "scyllasband":   "~131M",
    # Complete text-to-waveform totals from the model cards (the integrated 24 kHz
    # decoder is inside these numbers, not bolted on as a separate vocoder).
    "inflect_nano":  "3.96M",
    "inflect_micro": "9.36M",
    # Counted over the safetensors @ 53b28c0: acoustic 9.59M + Vocos 13.53M, plus the
    # 17.64M flow refiner on the default row. Cloning swaps the refiner for the 24.67M
    # prompted flow and adds a frozen WavLM-base-plus-sv speaker encoder (not counted).
    "steertts":        "40.8M",
    "steertts_noflow": "23.1M",
    # Computed from the checkpoint: 12.16M total, minus the enc_q posterior encoder
    # (training-only) = 8,912,048 deployed. The card rounds this to "8.5M".
    "vaniq":         "8.91M",
    "supratts":      "43.5M",   # 29.55M Glow-TTS + 13.93M HiFi-GAN (counted in-process); card's "29.6M" is acoustic only
    "soprano":       "80M",
    "moss_tts_nano": "100M",
    "moss_tts":      "8B",
    "moss_tts_v15":  "8B",
    "supertonic":    "99M",
    "maya1":         "3B",
    "voxtral":       "4B",
    "fish_15":       "~500M",
    "fish_s2":       "4B",
    "drama3":        "35.9B (MoE, 3B active)",
    "zonos":         "1.6B",
    "zonos2":        "8B (MoE, ~900M active)",
    "zonos3_mini":   "800M (MoE, ~100M active; Q4/Q8 GGUF)",   # card: 800M total, ~100M active
    "zonos3_small":  "61B (MoE, 3.9B active; NVFP4 experts)",   # card and safetensors: 61.5B total
    "openvoice":     "~100M",
    "styletts2":     "~148M",
    "vibevoice_7b":  "7B",
    "metavoice":     "1.2B",
    "step_editx":    "3B",
    "echo":          "2.8B",   # DiT generative model (safetensors count); +695M S1-DAC codec not counted (matches fish_15 convention)
    "breeze_tts2":   "3.47B",  # backbone + depth decoder, summed over model.parameters(); mimi codec not counted
    "miratts":       "0.5B",   # HF card "Model size 0.5B params" (BF16); FastBiCodec + FlashSR not counted
    "outetts":       "1B",     # Llama-3.2-1B backbone
    "parler":        "878M",   # parler-tts-mini-v1 safetensors total; large variant = 2.33B
    "melotts":       "~52M",   # MeloTTS-English checkpoint.pth (~208 MB fp32 / 4)
    "higgs_v3":      "4B",     # Qwen3 ~4B backbone (HF card); Higgs audio tokenizer not counted
    "dramabox":      "3.3B",   # LTX-2.3 audio-only DiT (IC-LoRA merged); 12B 4-bit text encoder not counted
    "dots_tts":      "2B",     # semantic encoder + LLM + flow-matching acoustic head (soar/SCA checkpoint)
}

# Canonical URL of the EXACT checkpoint each runner loads (HF model card, or the
# GitHub repo when that's the pinned source). Extracted from runners/*.py and the
# installed venv packages — keep in sync with the README model tables, which carry
# the same links. Consumed by arena/build_manifest.py for the post-vote reveal.
_HF = "https://huggingface.co/"
MODEL_URL = {
    "pocket":        "https://github.com/kyutai-labs/pocket-tts",
    "pocket_18m":    "https://github.com/kyutai-labs/pocket-tts",
    "velvet_small":  _HF + "YatharthS/VelvetVoice",
    "neutts_air":    _HF + "neuphonic/neutts-air",
    "neutts_nano":   _HF + "neuphonic/neutts-nano-q4-gguf",
    "neutts_mini":   _HF + "neuphonic/neutts-mini-1",
    "luxtts":        "https://github.com/ysharma3501/LuxTTS",
    "chatterbox":       _HF + "ResembleAI/chatterbox",
    "chatterbox_turbo": _HF + "ResembleAI/chatterbox-turbo",
    "f5tts":         _HF + "SWivid/F5-TTS",
    "coqui":         _HF + "coqui/XTTS-v2",
    "vibevoice":     _HF + "microsoft/VibeVoice-Realtime-0.5B",
    "vibevoice_15b": _HF + "microsoft/VibeVoice-1.5B",
    "vibevoice_7b":  _HF + "vibevoice/VibeVoice-7B",
    "omnivoice":     _HF + "k2-fsa/OmniVoice",
    "reverb":        _HF + "software-mansion/Reverb-TTS",
    "tontaube":      _HF + "TontaubeAI/TontaubeV1.1-int4",
    "zipvoice":      _HF + "k2-fsa/ZipVoice",
    "voxcpm":        _HF + "openbmb/VoxCPM2",
    "magpie":        _HF + "nvidia/magpie_tts_multilingual_357m",
    "qwentts":       _HF + "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
    "qwentts_06b":   _HF + "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
    "qwentts_06b_custom": _HF + "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
    "qwentts_fast":  _HF + "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
    "sopro":          _HF + "samuel-vitorino/sopro-v2-turbo",
    "sopro_streaming": _HF + "samuel-vitorino/sopro-v2-turbo",
    "audio8":        _HF + "Audio8/Audio8-TTS-Preview-0.6b",
    # Same weights as `audio8` — the fastpath repo ships only the inference code.
    "audio8_fast":   _HF + "scrappylabsai/audio8-tts-fastpath",
    "audio8_01b":    _HF + "Audio8/Audio8-TTS-Preview-0.1b",
    "audio8_realistic": _HF + "Edge0/Audio8-TTS-Realistic-0.6b",
    "indextts":      _HF + "IndexTeam/IndexTTS-2",
    "indextts25":    _HF + "IndexTeam/IndexTTS-2.5",
    "ming":          _HF + "inclusionAI/Ming-3.0-tts-0.5B",
    "ming_tiny":     _HF + "inclusionAI/Ming-3.0-tts-tiny",
    "phonon_31m":    _HF + "gradium/phonon-31m-en",
    "phonon_40m":    _HF + "gradium/phonon-40m-en",
    "auroratts":     _HF + "AuroraAI-Research/AuroraTTS-100K",
    "tinyvoca":      _HF + "n4ze3m/tiny-voca",
    "linnet":        _HF + "VoxRT/linnet-en-35m",
    "flock_junco":     _HF + "flockspeech/junco",
    "flock_goldfinch": _HF + "flockspeech/goldfinch",
    "woof":          _HF + "ConwayResearch/Underdog-Woof",
    "paradee":       _HF + "sahilmahendrakar/Paradee-8M-v1.3",
    "pivo":          _HF + "empero-ai/PiVo-1.4M",
    "chotu":         _HF + "KingNish/Chotu-TTS-v0.3",
    "ribt":          _HF + "municipal-robotics/ribt",
    "hojo_40m":      _HF + "HojoAI/Hojo-TTS-Light-40M",
    "hojo_80m":      _HF + "HojoAI/Hojo-TTS-Light",
    "sesame":        _HF + "sesame/csm-1b",
    "miso":          _HF + "MisoLabs/MisoTTS",
    "longcat_1b":    _HF + "meituan-longcat/LongCat-AudioDiT-1B",
    "longcat_3p5b":  _HF + "meituan-longcat/LongCat-AudioDiT-3.5B",
    "firered3":      _HF + "FireRedTeam/FireRedTTS3",
    "voxmel_06b":    _HF + "VoxDance-Lab/VoxMel-0.6B",
    "voxmel_03b":    _HF + "VoxDance-Lab/VoxMel-0.3B",
    "auk_base":      _HF + "tencent/AuK",
    "auk_flash":     _HF + "tencent/AuK-Flash",
    "orpheus":       _HF + "canopylabs/orpheus-3b-0.1-ft",
    "cosyvoice":     _HF + "FunAudioLLM/Fun-CosyVoice3-0.5B-2512",
    "lfm2_audio":    _HF + "LiquidAI/LFM2.5-Audio-1.5B",
    "lfm3_audio":    _HF + "LiquidAI/LFM3-Audio-2B",
    "miotts_01b":    _HF + "Aratako/MioTTS-0.1B",
    "miotts_06b":    _HF + "Aratako/MioTTS-0.6B",
    "mars5":         _HF + "Camb-ai/mars5-tts",
    "dia":           _HF + "nari-labs/Dia-1.6B-0626",
    "kokoro":        _HF + "hexgrad/Kokoro-82M",
    "kokoro_mlx":    _HF + "prince-canuma/Kokoro-82M",
    "kokoro_turbo":  _HF + "kirillvh/Kokoro-Turbo",
    "kittentts":     _HF + "KittenML/kitten-tts-nano-0.1",
    "kittentts08":   _HF + "KittenML/kitten-tts-nano-0.8",
    "kittentts2":     _HF + "KittenML/kitten-tts-2",
    "kittentts2_cpp": "https://github.com/KittenML/kitten-tts-2-cpp",
    "piper":         "https://github.com/OHF-Voice/piper1-gpl",
    "sanotts_amy":        _HF + "ampixa/sanoTTS",
    "sanotts_heart_nano": _HF + "ampixa/sanoTTS",
    "scyllasband":   _HF + "spybyscript/scyllasband",
    "inflect_nano":  _HF + "owensong/Inflect-Nano-v2",
    "inflect_micro": _HF + "owensong/Inflect-Micro-v2",
    "steertts":        _HF + "WhissleAI/steer-tts",
    "steertts_noflow": _HF + "WhissleAI/steer-tts",
    "vaniq":         _HF + "Abiray/Vaniq-Edge",
    "supratts":      _HF + "SupraLabs/SupraTTS-0.1-Beta",
    "soprano":       _HF + "ekwek/Soprano-1.1-80M",
    "moss_tts_nano": _HF + "OpenMOSS-Team/MOSS-TTS-Nano",
    "moss_tts":      _HF + "OpenMOSS-Team/MOSS-TTS",
    "moss_tts_v15":  _HF + "OpenMOSS-Team/MOSS-TTS-v1.5",
    "supertonic":    _HF + "Supertone/supertonic-3",
    "maya1":         _HF + "maya-research/maya1",
    "voxtral":       _HF + "mistralai/Voxtral-4B-TTS-2603",
    "fish_15":       _HF + "fishaudio/fish-speech-1.5",
    "fish_s2":       _HF + "fishaudio/s2-pro",
    "drama3":        "https://github.com/PedroMarinhoDev/ComfyUI-Drama3",
    "echo":          _HF + "jordand/echo-tts-base",
    "breeze_tts2":   _HF + "BreezeBlue/Breeze-TTS-2",
    "zonos":         _HF + "Zyphra/Zonos-v0.1-transformer",
    "zonos2":        _HF + "Zyphra/Zonos2",
    "zonos3_mini":   _HF + "Zyphra/ZONOS3-Mini",
    "zonos3_small":  _HF + "Zyphra/ZONOS3-Small",
    "openvoice":     _HF + "myshell-ai/OpenVoiceV2",
    "styletts2":     "https://github.com/yl4579/StyleTTS2",
    "metavoice":     _HF + "metavoiceio/metavoice-1B-v0.1",
    "step_editx":    _HF + "stepfun-ai/Step-Audio-EditX",
    "miratts":       _HF + "YatharthS/MiraTTS",
    "outetts":       _HF + "OuteAI/Llama-OuteTTS-1.0-1B",
    "parler":        _HF + "parler-tts/parler-tts-mini-v1",
    "melotts":       _HF + "myshell-ai/MeloTTS-English",
    "higgs_v3":      _HF + "bosonai/higgs-audio-v3-tts-4b",
    "dramabox":      "https://github.com/resemble-ai/DramaBox",
    "dots_tts":      _HF + "rednote-hilab/dots.tts-soar",
    "wavtts":        "https://github.com/cwx-worst-one/WavTTS",
    "voxtream3":     _HF + "herimor/voxtream3",
}

# Whether a model supports zero-shot voice cloning at runtime.
# "predefined": fixed speaker(s) / preset voices only.
# "cloning":    accepts a reference wav (or wav+text) at inference and matches that voice.
MODEL_KIND = {
    "piper":         "predefined",
    "kokoro":        "predefined",
    "kokoro_mlx":    "predefined",
    "kokoro_turbo":  "predefined",
    "kittentts":     "predefined",
    "kittentts08":   "predefined",
    "kittentts2":     "cloning",
    "kittentts2_cpp": "predefined",  # same model; this engine cannot clone raw audio
    "sanotts_amy":        "predefined",
    "sanotts_heart_nano": "predefined",
    "magpie":        "predefined",
    "vibevoice":     "predefined",
    "vibevoice_15b": "cloning",   # no preset voice — clones from a reference wav
    "scyllasband":   "predefined",
    "inflect_nano":  "predefined",   # one fixed synthetic voice, no wav cloning
    "inflect_micro": "predefined",
    "steertts":        "cloning",   # 2,825 real presets too — in _PRESET_AND_CLONE, fills both lenses
    "steertts_noflow": "cloning",
    "vaniq":         "predefined",   # one fixed voice, n_speakers=0, no wav cloning
    "supratts":      "predefined",   # single-speaker LJSpeech, no wav cloning
    "soprano":       "predefined",
    "supertonic":    "predefined",
    "luxtts":        "predefined",
    "pocket":        "cloning",
    "pocket_18m":    "cloning",     # 27 Kyutai preset voices (default anna) + zero-shot cloning; _PRESET_AND_CLONE
    "velvet_small":  "cloning",     # same 27 bundled preset states (default anna) + zero-shot cloning; _PRESET_AND_CLONE
    "chatterbox":       "cloning",
    "chatterbox_turbo": "cloning",
    "f5tts":         "cloning",
    "indextts":      "cloning",
    "indextts25":    "cloning",
    "ming":          "cloning",
    "ming_tiny":     "cloning",
    "phonon_31m":    "predefined",  # checkpoint default voice; cloning is Gradium's hosted API only
    "phonon_40m":    "predefined",
    "auroratts":     "predefined",  # single LJSpeech speaker, no cloning
    "tinyvoca":      "predefined",  # two presets (F2/M2), bench pins F2; no cloning
    "flock_junco":     "predefined",  # single LJSpeech voice, no cloning
    "flock_goldfinch": "predefined",  # single conversational voice, no cloning
    "linnet":        "predefined",  # 2 built-in voices; encoder unreleased, cloning licence-reserved
    "woof":          "predefined",  # 2 built-in voices (juno, mira); no voice encoder shipped
    "paradee":       "predefined",  # 8 Kokoro voices (4 en, 2 hi, 1 fr, 1 es); no cloning
    "pivo":          "predefined",  # 2 synthetic voices (Pi, Vo); no speaker encoder
    "chotu":         "predefined",  # 8 Kokoro English voices (runner uses af_heart); no cloning
    "ribt":          "cloning",     # af_heart default via bundled ref.wav + a reference encoder; _PRESET_AND_CLONE
    "hojo_40m":      "predefined",  # 15 voices, no cloning
    "hojo_80m":      "cloning",     # no preset voice; no-reference path clones the house ref
    "omnivoice":     "cloning",
    "reverb":        "cloning",
    "tontaube":      "cloning",   # 46 bundled reference voices (per language) + zero-shot cloning; _PRESET_AND_CLONE
    "zipvoice":      "cloning",
    "voxcpm":        "cloning",
    "coqui":         "cloning",
    "qwentts":       "cloning",
    "qwentts_06b":   "cloning",
    "qwentts_06b_custom": "predefined",
    "qwentts_fast":  "cloning",
    "sopro":          "cloning",
    "sopro_streaming": "cloning",
    # Both: `<|speaker:N|>` built-in voices AND zero-shot wav cloning, so both
    # slugs are in publish.py _PRESET_AND_CLONE and fill both lenses.
    "audio8":        "cloning",
    "audio8_fast":   "cloning",
    "audio8_01b":    "cloning",   # real <|speaker:N|> presets too — in _PRESET_AND_CLONE, fills both lenses
    "audio8_realistic": "cloning",  # ditto
    "sesame":        "cloning",
    "miso":          "cloning",
    "longcat_1b":    "cloning",
    "longcat_3p5b":  "cloning",
    "voxmel_06b":    "cloning",  # continuation cloning with transcript; no preset voice
    "voxmel_03b":    "cloning",
    "firered3":      "cloning",
    "auk_base":      "cloning",
    "auk_flash":     "cloning",
    "orpheus":       "predefined",   # named preset voices (tara, ...), no wav cloning
    "cosyvoice":     "cloning",
    "lfm2_audio":    "predefined",   # 4 preset voices (US/UK x m/f) via system prompt; no wav cloning
    "lfm3_audio":    "predefined",   # female/male (+US/UK) via system prompt; no wav cloning
    "miotts_01b":    "cloning",      # zero-shot clone; no-reference run = bundled chris clip
    "miotts_06b":    "cloning",
    "mars5":         "cloning",
    "dia":           "cloning",
    "neutts_air":    "cloning",
    "neutts_nano":   "cloning",
    "neutts_mini":   "cloning",     # 22 stock voices + zero-shot cloning; _PRESET_AND_CLONE
    "moss_tts_nano": "cloning",
    "moss_tts":      "cloning",
    "moss_tts_v15":  "cloning",
    "maya1":         "predefined",   # voice-description preset, no wav cloning
    "voxtral":       "cloning",      # cuda/vLLM path clones; MLX path preset-only
    "fish_15":       "cloning",
    "fish_s2":       "cloning",
    "drama3":        "cloning",
    "zonos":         "cloning",
    "zonos2":        "cloning",   # no preset voice — zero-shot clones from a reference wav
    "zonos3_mini":   "cloning",   # 27 shipped preset voices (per-language: Wyatt/Gaspard/Rodrigo) + zero-shot cloning; _PRESET_AND_CLONE
    "zonos3_small":  "cloning",
    "openvoice":     "cloning",
    "styletts2":     "cloning",
    "vibevoice_7b":  "cloning",
    "metavoice":     "cloning",
    "step_editx":    "cloning",
    "echo":          "cloning",   # no preset voice — zero-shot clones from a reference wav
    "breeze_tts2":   "cloning",   # voice-design path exists but holds no stable speaker (37.7 Hz F0 drift pinned) — see runner docstring
    "miratts":       "cloning",   # no preset voice — zero-shot clones from a reference wav
    "outetts":       "cloning",   # clones from a reference wav; ALSO has preset voices (default lens)
    "parler":        "predefined",   # voice set by a text description, no wav cloning
    "melotts":       "predefined",   # VITS preset speakers (EN-US), no wav cloning
    "higgs_v3":      "cloning",   # zero-shot cloning; no-reference run = its own default voice
    "dramabox":      "cloning",   # 10s+ wav cloning; no-reference run = prompt-described voice
    "dots_tts":      "cloning",   # zero-shot cloning (+ ref transcript); no-reference run = bundled chris clip
    "wavtts":        "cloning",   # no preset voice — zero-shot clones from ref wav + sibling .txt
    "voxtream3":     "cloning",   # no preset voice — pure zero-shot cloner; NO_PRESET_VOICE
}


# Release month (YYYY-MM) per model. Sourced programmatically from the canonical
# checkpoint repo's creation date — HF `createdAt` / GitHub `created_at` — which is
# the first public appearance of the weights, a faithful release proxy at month
# granularity. Variants sharing a checkpoint share its date (qwentts/qwentts_fast).
# NOTE: piper is dated to the ORIGINAL rhasspy/piper engine (2023-01); MODEL_URL
# points at the later piper1-gpl GPL re-home (2025), which would misdate a classic.
MODEL_RELEASE = {
    "pocket":        "2026-01",
    "pocket_18m":    "2026-10",
    "velvet_small":  "2026-11",
    "neutts_air":    "2025-09",
    "neutts_nano":   "2025-12",
    "neutts_mini":   "2026-12",
    "luxtts":        "2026-01",
    "chatterbox":       "2025-04",
    "chatterbox_turbo": "2025-12",
    "f5tts":         "2024-10",
    "coqui":         "2023-10",
    "vibevoice":     "2025-12",
    "vibevoice_15b": "2025-08",
    "vibevoice_7b":  "2025-09",
    "omnivoice":     "2026-03",
    "reverb":        "2026-11",  # GitHub repo 2026-11-06, HF card 2026-11-19
    "tontaube":      "2026-11",  # HF repo created 2026-11-10 (v1.1.0)
    "zipvoice":      "2025-06",
    "voxcpm":        "2026-04",
    "magpie":        "2025-12",
    "qwentts":       "2026-01",
    "qwentts_06b":   "2026-01",
    "qwentts_06b_custom": "2026-01",
    "qwentts_fast":  "2026-01",
    "sopro":          "2026-08",
    "sopro_streaming": "2026-08",
    "audio8":        "2026-07",   # HF repo created 2026-07-28
    "audio8_fast":   "2026-08",   # fastpath repo created 2026-08-02
    "audio8_01b":    "2026-08",   # HF repo created 2026-08-19
    "audio8_realistic": "2026-10",  # HF repo created 2026-10-14
    "indextts":      "2025-06",
    "indextts25":    "2026-08",
    "ming":          "2026-10",
    "ming_tiny":     "2026-10",
    "phonon_31m":    "2026-10",   # HF repo created 2026-10-19
    "phonon_40m":    "2026-10",
    "auroratts":     "2026-10",   # HF repo created 2026-10-22
    "tinyvoca":      "2026-11",   # GitHub repo + HF release 2026-11-14
    "flock_junco":     "2026-11",   # HF repo created 2026-11-10
    "flock_goldfinch": "2026-11",
    "linnet":        "2026-11",   # HF repo created 2026-11-04
    "woof":          "2026-11",   # HF repo created 2026-11-05
    "paradee":       "2026-11",   # v1.3 posted 2026-11-09 (v1.0 was 2026-10)
    "pivo":          "2026-11",   # HF repo + tech report Nov 2026
    "chotu":         "2026-11",   # HF repo created 2026-11-26; v0.3.4-s15 weights updated 2026-12-15
    "ribt":          "2026-11",   # code + weights public 2026-11-05 (release.toml dated 2026-10-17)
    "hojo_40m":      "2026-08",   # v2 weights benched (HF 2026-08-19); first 40M release 2026-06
    "hojo_80m":      "2026-08",   # v2 weights benched (HF 2026-08-21); v1 released 2026-05
    "sesame":        "2025-03",
    "miso":          "2026-05",
    "longcat_1b":    "2026-03",
    "longcat_3p5b":  "2026-03",
    "voxmel_06b":    "2026-11",   # HF repo created 2026-11-10
    "voxmel_03b":    "2026-11",
    "firered3":      "2026-08",
    "auk_base":      "2026-09",
    "auk_flash":     "2026-09",
    "orpheus":       "2025-03",
    "cosyvoice":     "2025-12",
    "lfm2_audio":    "2025-12",
    "lfm3_audio":    "2026-10",
    "miotts_01b":    "2026-02",
    "miotts_06b":    "2026-02",
    "mars5":         "2024-06",
    "dia":           "2025-06",
    "kokoro":        "2024-12",
    "kokoro_mlx":    "2024-12",   # same Kokoro-82M checkpoint (MLX backend) — shares its date
    "kokoro_turbo":  "2026-11",
    "kittentts":     "2025-08",
    "kittentts08":   "2026-02",
    "kittentts2":     "2026-09",
    "kittentts2_cpp": "2026-09",
    "piper":         "2023-01",   # original rhasspy/piper engine, not the piper1-gpl re-home
    "sanotts_amy":        "2026-07",   # sanotts 0.1.0, 2026-07-13
    "sanotts_heart_nano": "2026-09",   # new voice in 0.5.0, 2026-09-04
    "scyllasband":   "2026-11",   # v3-20261104 (v1 was 2026-07)
    "inflect_nano":  "2026-07",   # v2.0.0 2026-07-24 (v1 was 2026-06)
    "inflect_micro": "2026-07",
    "steertts":        "2026-10",   # HF repo created 2026-10-15
    "steertts_noflow": "2026-10",
    "vaniq":         "2026-08",   # v1.0.1, repo last updated 2026-08-02
    "supratts":      "2026-09",   # 0.1-Beta, HF repo created 2026-09-27
    "soprano":       "2026-01",
    "moss_tts_nano": "2026-04",
    "moss_tts":      "2026-02",
    "moss_tts_v15":  "2026-05",
    "supertonic":    "2026-05",
    "maya1":         "2025-10",
    "voxtral":       "2025-11",
    "fish_15":       "2024-11",
    "fish_s2":       "2026-03",
    "drama3":        "2026-10",
    "echo":          "2025-12",
    "breeze_tts2":   "2026-08",
    "zonos":         "2025-02",
    "zonos2":        "2026-06",
    "zonos3_mini":   "2026-11",   # weights + runtime public 2026-11-09
    "zonos3_small":  "2026-12",   # HF repo created 2026-12-17
    "openvoice":     "2024-04",
    "styletts2":     "2023-06",
    "metavoice":     "2024-02",
    "step_editx":    "2025-10",
    "miratts":       "2025-12",
    "outetts":       "2025-04",
    "parler":        "2024-06",
    "melotts":       "2024-02",
    "higgs_v3":      "2026-06",
    "dramabox":      "2026-04",
    "dots_tts":      "2026-06",
    "wavtts":        "2026-05",
    "voxtream3":     "2026-12",  # HF repo created 2026-12-06
}

_MONTHS = ("", "Jan", "Feb", "Mar", "Apr", "May", "Jun",
           "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def _release_label(model):
    """Human label for the Released column, e.g. 'May 2026'; '' when unknown."""
    ym = MODEL_RELEASE.get(model)
    if not ym:
        return ""
    y, m = ym.split("-")
    return f"{_MONTHS[int(m)]} {y}"


def _release_sort(model):
    """Numeric YYYYMM for the data-sort attr (parseFloat-friendly, chronological);
    None when unknown so the cell sorts to the bottom like other missing values."""
    ym = MODEL_RELEASE.get(model)
    if not ym:
        return None
    y, m = ym.split("-")
    return int(y) * 100 + int(m)


def _release_td(model, cls="muted"):
    """A sortable Released table cell: 'May 2026' display, numeric YYYYMM data-sort."""
    s = _release_sort(model)
    ds = f' data-sort="{s}"' if s is not None else ' data-sort=""'
    return f'<td class="{cls}"{ds}>{escape(_release_label(model) or "—")}</td>'


_SIZE_UNIT = {"K": 1e3, "M": 1e6, "B": 1e9}


def _size_num(model):
    """Param count from the MODEL_SIZE cell for numeric sorting: "95.6K"->95600,
    "1.40M (585K ...)"->1.4e6, "~1B"/"<100M" strip the prefix. "~25MB" (piper, a
    disk size) reads as 25M. None when there is no leading number."""
    s = MODEL_SIZE.get(model, "").lstrip("~<").strip()
    num = ""
    for ch in s:
        if ch.isdigit() or ch == ".":
            num += ch
        else:
            break
    if not num:
        return None
    mult = _SIZE_UNIT.get(s[len(num):].strip()[:1].upper())
    return float(num) * mult if mult else None


def _size_td(model, cls="muted"):
    """A Size table cell with a numeric data-sort, so "95.6K" sorts below "1B"."""
    s = _size_num(model)
    ds = f' data-sort="{s:g}"' if s is not None else ' data-sort=""'
    return f'<td class="{cls}"{ds}>{escape(MODEL_SIZE.get(model, "—"))}</td>'


# ---------------------------------------------------------------------------
# Capability matrix data — the structured source behind the Capabilities page.
# Lifted from the curated README model tables (single values, kept in sync with
# them). License / SR / Expressive / Langs mirror the README cells verbatim; the
# README stays hand-maintained for now (single-sourcing it from these dicts is a
# deferred follow-up). MODEL_CROSSLINGUAL is curated separately (see below).
# ---------------------------------------------------------------------------

# Output sample rate, as shown in the README (e.g. "44.1k").
MODEL_SR = {
    "kittentts": "24k", "kokoro": "24k", "kokoro_mlx": "24k", "kokoro_turbo": "24k", "lfm2_audio": "24k", "lfm3_audio": "24k", "luxtts": "22.05k",
    "kittentts2": "24k", "kittentts2_cpp": "24k", "kittentts08": "24k",
    "magpie": "22.05k", "maya1": "24k", "melotts": "44.1k", "orpheus": "24k",
    "outetts": "44.1k", "parler": "44.1k", "piper": "22.05k", "scyllasband": "24k", "soprano": "32k",
    "sanotts_amy": "22.05k", "sanotts_heart_nano": "24k",
    "inflect_nano": "24k", "inflect_micro": "24k", "vaniq": "24k", "supratts": "22.05k",
    "steertts": "24k", "steertts_noflow": "24k", "phonon_31m": "24k", "phonon_40m": "24k",
    "auroratts": "22.05k", "tinyvoca": "24k", "linnet": "24k", "flock_junco": "24k", "flock_goldfinch": "24k",
    "woof": "24k", "ribt": "24k",
    "paradee": "24k", "pivo": "16k", "chotu": "24k",
    "hojo_40m": "24k", "hojo_80m": "24k",
    "supertonic": "24k", "vibevoice": "24k", "voxtral": "24k", "chatterbox": "24k",
    "chatterbox_turbo": "24k", "coqui": "24k", "cosyvoice": "24k", "dia": "44.1k",
    "breeze_tts2": "24k",
    "dots_tts": "48k", "dramabox": "48k", "echo": "44.1k", "f5tts": "24k",
    "fish_15": "44.1k", "fish_s2": "44.1k", "drama3": "44.1k", "higgs_v3": "24k", "indextts": "22.05k", "indextts25": "22.05k",
    "voxmel_06b": "24k", "voxmel_03b": "24k",
    "firered3": "24k", "auk_base": "24k", "auk_flash": "24k",
    "longcat_1b": "24k", "longcat_3p5b": "24k", "mars5": "24k", "metavoice": "48k",
    "miotts_01b": "44.1k", "miotts_06b": "44.1k", "miratts": "48k", "miso": "24k", "ming": "44.1k", "ming_tiny": "44.1k",
    "moss_tts": "24k", "moss_tts_v15": "24k", "moss_tts_nano": "48k",
    "neutts_air": "24k", "neutts_nano": "24k", "neutts_mini": "24k", "omnivoice": "24k", "reverb": "24k", "tontaube": "48k", "openvoice": "22.05k",
    "pocket": "24k", "pocket_18m": "24k", "velvet_small": "48k", "qwentts": "24k", "qwentts_06b": "24k", "qwentts_06b_custom": "24k",
    "qwentts_fast": "24k", "sopro": "24k", "sopro_streaming": "24k",
    "audio8": "44.1k", "audio8_fast": "44.1k", "audio8_01b": "44.1k", "audio8_realistic": "44.1k", "sesame": "24k",
    "step_editx": "24k", "styletts2": "24k", "vibevoice_15b": "24k", "vibevoice_7b": "24k",
    "voxcpm": "48k", "wavtts": "16k", "voxtream3": "24k", "zipvoice": "24k", "zonos": "44.1k", "zonos2": "44.1k", "zonos3_mini": "44.1k", "zonos3_small": "44.1k",
}

# Explicit emotion/delivery control offered (tags / desc / knob / emo-ref / —);
# "*" = a caveat applies (see docs/expressive-control.md). "—" = none.
MODEL_EXPRESSIVE = {
    "kittentts": "—", "kokoro": "—", "kokoro_mlx": "—", "kokoro_turbo": "—", "lfm2_audio": "—", "lfm3_audio": "—", "luxtts": "—",
    "kittentts2": "tags", "kittentts2_cpp": "tags", "kittentts08": "—",
    "magpie": "emotion voices*", "maya1": "tags + desc", "melotts": "—", "orpheus": "tags",
    "outetts": "—", "parler": "desc*", "piper": "—", "scyllasband": "3 knobs",
    # scyllasband: intensity + pace + pitch (v3; v1 had six affect axes).
    "sanotts_amy": "knob", "sanotts_heart_nano": "knob",
    # speed + variation (latent noise scale). No emotion/style control.
    "inflect_nano": "2 knobs", "inflect_micro": "2 knobs",
    "steertts": "12 knobs + tags", "steertts_noflow": "12 knobs + tags",
    "phonon_31m": "knob", "phonon_40m": "knob",  # duration_delta (speaking rate)
    "auroratts": "2 knobs",  # speed + pitch_shift
    "tinyvoca": "3 knobs",  # speed + pitch_shift + pitch_range
    "flock_junco": "knob",  # speed only
    "flock_goldfinch": "tags",  # [laugh] [breath] [sigh] [lipsmack] [throat] [noise] + speed
    "linnet": "—",  # temp/cfg/seed are sampling knobs, not style control
    "woof": "—",  # temp/seed only
    "paradee": "knob", "pivo": "knob",  # speed only
    "chotu": "—",
    "ribt": "—",  # pitch/rate/accent are global offsets, not style control
    "hojo_40m": "—", "hojo_80m": "—",  # pinyin override only; style control is on the roadmap
    # length_scale only; noise scales are hardcoded in upstream's synthesize().
    "vaniq": "knob",
    # length scale + latent noise + duration-predictor noise. No emotion/style control.
    "supratts": "3 knobs",
    "soprano": "—", "supertonic": "tags",
    "vibevoice": "—", "voxtral": "—", "chatterbox": "knob", "chatterbox_turbo": "tags*",
    "coqui": "—", "cosyvoice": "desc", "dia": "tags", "dots_tts": "—", "dramabox": "desc",
    # inline (laugh)/[笑] vocal events + a free-text instruction that steers delivery.
    "breeze_tts2": "tags + desc",
    "echo": "tags", "f5tts": "—", "fish_15": "—", "fish_s2": "tags", "drama3": "tags + desc", "higgs_v3": "tags",
    "indextts": "emo-ref + desc + knob", "indextts25": "emo-ref + desc + knob", "longcat_1b": "—", "longcat_3p5b": "—", "mars5": "—",
    "voxmel_06b": "—", "voxmel_03b": "—",
    "firered3": "—", "auk_base": "—", "auk_flash": "—",
    "metavoice": "—", "miotts_01b": "—", "miotts_06b": "—", "miratts": "knob", "miso": "—",
    "ming": "tags + desc",
    "ming_tiny": "tags + desc",
    "moss_tts": "—", "moss_tts_v15": "tags (pause)", "moss_tts_nano": "—", "neutts_air": "—",
    "neutts_nano": "—", "neutts_mini": "—", "omnivoice": "tags*", "reverb": "—", "tontaube": "5 knobs + style", "openvoice": "knob", "pocket": "—", "pocket_18m": "—", "velvet_small": "desc + knob*",
    "qwentts": "—", "qwentts_06b": "—",
    # CustomVoice instruct control is unverified pending a runtime check (card/table conflict).
    "qwentts_06b_custom": "—", "qwentts_fast": "—",
    "sopro": "—", "sopro_streaming": "—",
    # `<|speaker:N|>` selects a built-in voice; no emotion/style control documented.
    "audio8": "—", "audio8_fast": "—", "audio8_01b": "—", "audio8_realistic": "—",
    "sesame": "—", "step_editx": "tags + desc",
    "styletts2": "knob", "vibevoice_15b": "—", "vibevoice_7b": "—", "voxcpm": "desc",
    "wavtts": "—", "voxtream3": "knob", "zipvoice": "—", "zonos": "emo-ref + knob", "zonos2": "knob", "zonos3_mini": "steer + 3 knobs", "zonos3_small": "tags + desc",  # emotion/accent/voice-design steering + loudness/fmax/rate buckets
}

# License string as shown in the README (the precise truth; the commercial-OK
# filter is a coarse heuristic derived from it — see _is_commercial).
MODEL_LICENSE = {
    "kittentts": "Apache 2.0", "kokoro": "Apache 2.0", "kokoro_mlx": "Apache 2.0", "kokoro_turbo": "Apache 2.0",
    "kittentts2": "Stellon Labs Community", "kittentts2_cpp": "Stellon Labs Community", "kittentts08": "Apache 2.0",
    "lfm2_audio": "LFM Open v1.0", "lfm3_audio": "LFM Open v1.0",
    "luxtts": "MIT", "magpie": "NVIDIA OML", "maya1": "Apache 2.0", "melotts": "MIT",
    "orpheus": "Apache 2.0", "outetts": "CC-BY-NC-SA 4.0 + Llama 3.2", "parler": "Apache 2.0",
    "piper": "GPL-3.0", "scyllasband": "Apache 2.0", "soprano": "Apache 2.0",
    "sanotts_amy": "GPL-3.0", "sanotts_heart_nano": "GPL-3.0",
    "inflect_nano": "Apache 2.0", "inflect_micro": "Apache 2.0", "vaniq": "MIT", "supratts": "MIT",
    "steertts": "MIT code / CC-BY-NC 4.0 weights", "steertts_noflow": "MIT code / CC-BY-NC 4.0 weights",
    "phonon_31m": "Apache 2.0", "phonon_40m": "CC BY-NC 4.0",
    "auroratts": "Apache 2.0",
    "tinyvoca": "Apache 2.0",
    "flock_junco": "Apache 2.0 (Vocos MIT)", "flock_goldfinch": "Apache 2.0 (Vocos MIT)",
    "linnet": "Apache 2.0 code / Linnet Weights License",
    "woof": "Underdog Non-Commercial 1.0",
    "paradee": "Apache 2.0", "pivo": "Apache 2.0 + BSD (vocoder)",
    "chotu": "Apache 2.0",
    "ribt": "MIT",
    "hojo_40m": "Apache 2.0", "hojo_80m": "Apache 2.0",
    "supertonic": "MIT + OpenRAIL-M",
    "vibevoice": "MIT", "voxtral": "CC-BY-NC 4.0", "chatterbox": "MIT",
    "chatterbox_turbo": "MIT", "coqui": "CPML (non-commercial)", "cosyvoice": "Apache 2.0",
    "dia": "Apache 2.0", "dots_tts": "Apache 2.0", "dramabox": "LTX-2 Community (NC)",
    "breeze_tts2": "BreezeBlue Research (NC)",
    "echo": "CC-BY-NC-SA 4.0", "f5tts": "CC-BY-NC", "fish_15": "CC-BY-NC-SA 4.0",
    "fish_s2": "Research (non-commercial)", "drama3": "Research (non-commercial)", "higgs_v3": "Research (NC)", "indextts": "bilibili Model License", "indextts25": "bilibili Model License",
    # AuK weights are MIT; mandatory Qwen2.5-Omni-3B is qwen-research (NC).
    "voxmel_06b": "Apache 2.0", "voxmel_03b": "Apache 2.0",
    "firered3": "Apache 2.0",
    "auk_base": "MIT code / Qwen Research (NC) encoder",
    "auk_flash": "MIT code / Qwen Research (NC) encoder",
    "longcat_1b": "MIT", "longcat_3p5b": "MIT", "mars5": "AGPL-3.0", "metavoice": "Apache 2.0",
    "miotts_01b": "Falcon-LLM", "miotts_06b": "Apache 2.0", "miratts": "MIT", "miso": "Modified MIT", "ming": "MIT", "ming_tiny": "MIT",
    "moss_tts": "Apache 2.0", "moss_tts_v15": "Apache 2.0", "moss_tts_nano": "Apache 2.0",
    "neutts_air": "Apache 2.0", "neutts_nano": "Apache 2.0", "neutts_mini": "NeuTTS Open License 1.1",
    "omnivoice": "Apache 2.0 code / CC-BY-NC weights",
    "reverb": "Apache 2.0 code / CC-BY-NC 4.0 weights",
    "tontaube": "Tontaube Community 1.0 (free < €200K revenue)",
    "openvoice": "MIT", "pocket": "Apache 2.0", "pocket_18m": "MIT code / CC-BY-4.0 weights", "velvet_small": "Apache 2.0 code / CC-BY-4.0 weights", "qwentts": "Apache 2.0",
    "qwentts_06b": "Apache 2.0", "qwentts_06b_custom": "Apache 2.0", "qwentts_fast": "Apache 2.0 weights / MIT wrapper",
    "sopro": "Apache 2.0", "sopro_streaming": "Apache 2.0",
    "audio8": "Apache 2.0", "audio8_fast": "Apache 2.0", "audio8_realistic": "Apache 2.0",
    # The 0.1B is NOT Apache like the 0.6B: revenue-capped custom licence
    # (commercial use permitted only under US$2M annual revenue).
    "audio8_01b": "Audio8 Community v1.0",
    "sesame": "Apache 2.0", "step_editx": "Apache 2.0", "styletts2": "MIT", "vibevoice_15b": "MIT",
    "vibevoice_7b": "MIT", "voxcpm": "Apache 2.0", "wavtts": "MIT code / CC-BY-NC 4.0 weights", "voxtream3": "MIT + Apache 2.0 code / CC-BY-NC 4.0 weights",
    "zipvoice": "Apache 2.0", "zonos": "Apache 2.0", "zonos2": "Apache 2.0", "zonos3_mini": "Apache 2.0", "zonos3_small": "Apache 2.0",
}

# Language coverage cell from the README: "✓" multilingual, "✓ (N)"/"✓ (zh+en)"
# with detail, "—"/"— (en)" English-only. _is_multilingual keys off the leading ✓.
MODEL_LANGS = {
    "kittentts": "—", "kokoro": "✓", "kokoro_mlx": "✓", "kokoro_turbo": "— (en)", "lfm2_audio": "— (en)", "lfm3_audio": "✓ (18)", "luxtts": "—",
    "kittentts2": "✓ (16)", "kittentts2_cpp": "✓ (16)", "kittentts08": "—",
    "magpie": "✓ (9)", "maya1": "—", "melotts": "✓ (4)", "orpheus": "— (en)",
    "outetts": "✓ (12)", "parler": "—", "piper": "✓", "scyllasband": "✓ (6)",
    # sanoTTS supports six languages, but the two benched voices are English-only.
    "sanotts_amy": "— (en)", "sanotts_heart_nano": "— (en)",
    "inflect_nano": "— (en)", "inflect_micro": "— (en)", "vaniq": "— (en)", "supratts": "— (en)",
    "steertts": "— (en)", "steertts_noflow": "— (en)", "phonon_31m": "— (en)", "phonon_40m": "✓ (5)",
    "auroratts": "— (en)", "tinyvoca": "— (en)", "linnet": "— (en)", "flock_junco": "— (en)", "flock_goldfinch": "— (en)",
    "woof": "— (en)", "ribt": "— (en)",
    "paradee": "✓ (4)", "pivo": "— (en)", "chotu": "— (en)",
    "hojo_40m": "✓ (zh+en)", "hojo_80m": "✓ (zh+en)",
    "soprano": "—",
    "supertonic": "✓ (31)", "vibevoice": "—", "voxtral": "✓", "chatterbox": "—",
    "chatterbox_turbo": "—", "coqui": "✓ (17)", "cosyvoice": "✓", "dia": "—",
    "breeze_tts2": "✓ (zh+en)",
    "dots_tts": "✓ (24)", "dramabox": "— (en)", "echo": "—", "f5tts": "✓ (zh+en)",
    "fish_15": "✓", "fish_s2": "✓ (80+)", "drama3": "✓", "higgs_v3": "✓ (100)", "indextts": "✓ (zh+en)", "indextts25": "✓ (5)",
    "voxmel_06b": "✓ (zh+en)", "voxmel_03b": "✓ (zh+en)",
    "firered3": "✓ (24)", "auk_base": "✓", "auk_flash": "✓",
    "longcat_1b": "✓ (zh+en)", "longcat_3p5b": "✓ (zh+en)", "mars5": "—", "metavoice": "—",
    "miotts_01b": "✓ (en+ja)", "miotts_06b": "✓ (en+ja)", "miratts": "—", "miso": "— (en)", "ming": "✓ (7)", "ming_tiny": "✓ (7)",
    "moss_tts": "✓ (20)", "moss_tts_v15": "✓ (31)", "moss_tts_nano": "✓ (zh+en)",
    "neutts_air": "—", "neutts_nano": "✓ (4)", "neutts_mini": "✓ (9)", "omnivoice": "✓ (600+)", "reverb": "✓ (7)", "tontaube": "✓ (7)", "openvoice": "✓",
    "pocket": "✓ (7)", "pocket_18m": "— (en)", "velvet_small": "— (en)", "qwentts": "✓ (10)", "qwentts_06b": "✓ (10)", "qwentts_06b_custom": "✓ (10)",
    "qwentts_fast": "✓ (10)", "sopro": "✓ (4)", "sopro_streaming": "✓ (4)",
    "audio8": "✓ (11)", "audio8_fast": "✓ (11)", "audio8_01b": "✓ (11)", "audio8_realistic": "✓ (23)",
    "sesame": "—", "step_editx": "—",
    "styletts2": "—", "vibevoice_15b": "—", "vibevoice_7b": "—", "voxcpm": "✓ (30)",
    "wavtts": "✓ (zh+en)", "voxtream3": "✓ (80)", "zipvoice": "✓ (zh+en)", "zonos": "✓", "zonos2": "—", "zonos3_mini": "✓", "zonos3_small": "✓ (100+)",
}

# --- Registry-drift guard -------------------------------------------------
# Every model must appear in ALL capability registries: a missing key silently
# renders "—" cells on Capabilities and mislabels licenses via _is_commercial.
# Fails at import time (publish.py imports this module) so drift can't ship.
_REGISTRIES = {
    "MODEL_DISPLAY_NAMES": MODEL_DISPLAY_NAMES, "MODEL_SIZE": MODEL_SIZE,
    "MODEL_URL": MODEL_URL, "MODEL_KIND": MODEL_KIND, "MODEL_RELEASE": MODEL_RELEASE,
    "MODEL_SR": MODEL_SR, "MODEL_EXPRESSIVE": MODEL_EXPRESSIVE,
    "MODEL_LICENSE": MODEL_LICENSE, "MODEL_LANGS": MODEL_LANGS,
}
# The expected set MUST include harness.MODELS, not just the union of the
# registries. A model absent from EVERY registry contributes nothing to that
# union, so it was invisible to this check — the guard caught partial
# registration but not zero registration. `scyllasband` shipped to gh-pages
# exactly that way (2026-07-20): it rendered as the raw slug with empty
# size/kind/license/SR/language cells, and nothing failed. harness.MODELS is
# the real source of truth for "what models exist", so fold it in.
import harness as _harness  # stdlib-only at module level; no import cost, no cycle

_HARNESS_MODELS = {_m[0] for _m in _harness.MODELS}
_ALL_REGISTRY_MODELS = set().union(
    *(d.keys() for d in _REGISTRIES.values())) | _HARNESS_MODELS
_REGISTRY_DRIFT = {name: sorted(_ALL_REGISTRY_MODELS - d.keys())
                   for name, d in _REGISTRIES.items() if _ALL_REGISTRY_MODELS - d.keys()}
if _REGISTRY_DRIFT:
    raise AssertionError(
        "model registry drift — these registries are missing models that "
        "harness.MODELS or another registry declares. Every model in "
        "harness.MODELS must appear in ALL registries, or it renders on the "
        f"board as a raw slug with empty capability cells: {_REGISTRY_DRIFT}")

# --- Language-cell / canonical-prompt consistency guard --------------------
# harness.MODELS' `langs` field is the set of BENCH PROMPT languages a model
# actually runs; MODEL_LANGS is the README cell. They are NOT the same
# predicate, and the implication only runs one way: a model that synthesizes a
# NON-ENGLISH canonical prompt is necessarily multilingual, so any langs beyond
# {"en"} REQUIRE a ✓ cell. The converse is legitimately false — longcat/miotts/
# wavtts/indextts/f5tts are multilingual (zh+en, en+ja) in languages this bench
# has no prompt for, so they are ✓ with langs == {"en"}.
# Caught three rows on 2026-08-15 (melotts, neutts_nano, pocket): all three load
# a real per-language checkpoint for FR and had already benched the French
# prompt, while the board advertised them as English-only.
_LANG_CELL_DRIFT = sorted(
    _m for _m, _langs in ((_e[0], _e[3]) for _e in _harness.MODELS)
    if set(_langs) - {"en"} and not MODEL_LANGS.get(_m, "").startswith("✓"))
if _LANG_CELL_DRIFT:
    raise AssertionError(
        "language-cell drift — these models run a non-English canonical prompt "
        "(harness.MODELS langs beyond {'en'}) but their MODEL_LANGS cell claims "
        "English-only, so the board understates them: "
        f"{_LANG_CELL_DRIFT}")


# Tokens in a license string that signal NON-commercial / research-only use.
_NONCOMMERCIAL_TOKENS = ("NC", "non-commercial", "Non-commercial", "Non-Commercial", "CPML", "Research")


def _is_multilingual(model):
    """True if the model synthesizes more than English (README ✓ in the langs cell)."""
    return MODEL_LANGS.get(model, "").startswith("✓")


def _is_commercial(model):
    """Coarse 'commercial use permitted' flag derived from the license string.
    The Capabilities table always shows the exact license too — this only drives
    the convenience filter, so it errs toward the literal NC/Research signal."""
    lic = MODEL_LICENSE.get(model, "")
    return bool(lic) and not any(tok in lic for tok in _NONCOMMERCIAL_TOKENS)


def _sr_hz(model):
    """Numeric sample rate in Hz from the 'NN.Nk' README cell, for sortable cells."""
    s = MODEL_SR.get(model, "")
    try:
        return int(float(s.rstrip("k")) * 1000) if s.endswith("k") else None
    except ValueError:
        return None


# Cross-lingual voice cloning: clones a voice from a reference in one language and
# speaks a DIFFERENT one in that same voice. CURATED, not derived — each entry was
# verified against the model's card/paper (2026-06-30). ming (2026-10-20): upstream cookbook says the reference carries
# the voice "not the language", and the English house ref spoke fr/es at WER 0.0/0.07;
# ming_tiny: same English ref spoke fr/es at WER 0.0/0.0 (Linux smoke 2026-10-20). tontaube: English house ref spoke fr/es at WER 0.0/0.07 (Linux smoke 2026-11-19). A multilingual cloner is NOT
# automatically cross-lingual: longcat (1B/3.5B), miotts (0.1B/0.6B), and voxtral are
# multilingual cloners documented to clone only within a single language, so they are
# omitted. Multilingual cloners with no documented cross-lingual transfer are also
# left out (fish_15, fish_s2, moss_tts_nano, voxcpm, wavtts, zipvoice) — flagged only
# on positive evidence. Everything not listed (incl. all English-only cloners) is False.
MODEL_CROSSLINGUAL = {
    "auk_base", "auk_flash",
    "coqui", "cosyvoice", "dots_tts", "f5tts", "higgs_v3", "indextts", "indextts25", "moss_tts",
    "ming", "ming_tiny", "moss_tts_v15", "neutts_mini", "omnivoice", "openvoice", "outetts", "qwentts", "qwentts_06b",
    "qwentts_fast", "reverb", "tontaube", "voxtream3", "zonos", "zonos3_small",
}


def _is_crosslingual(model):
    """True if the model can clone a voice and then speak a different language in it
    (curated per-model — see MODEL_CROSSLINGUAL)."""
    return model in MODEL_CROSSLINGUAL


def _ds(val):
    """data-sort attribute for numeric cells; empty when None."""
    return f' data-sort="{val}"' if val is not None else ' data-sort=""'


def _read_meta(run_dir):
    """Read meta.json from a results dir; return None if missing or invalid."""
    p = run_dir / "meta.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _rig_summary(meta):
    """One-line human summary like 'AMD Ryzen 9 9950X3D · RTX 5090 32GB · 128 GB RAM · Windows 11'."""
    if not meta:
        return ""
    parts = []
    if meta.get("cpu"):
        cpu = meta["cpu"]
        if meta.get("cpu_cores_physical"):
            cpu = f"{cpu} ({meta['cpu_cores_physical']}C)"
        parts.append(cpu)
    if meta.get("gpu"):
        gpu = meta["gpu"]
        if meta.get("gpu_vram_gb"):
            gpu = f"{gpu} {meta['gpu_vram_gb']}GB"
        parts.append(gpu)
    if meta.get("ram_gb"):
        parts.append(f"{meta['ram_gb']} GB RAM")
    if meta.get("os"):
        parts.append(meta["os"])
    return " · ".join(parts)


def _read_csv(csv_path):
    rows = []
    with csv_path.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            for k in ("ttfa_ms", "gen_s", "audio_s", "rtf",
                      "peak_mem_mb", "peak_vram_mb", "wall_s"):
                v = r.get(k)
                r[k] = float(v) if v not in (None, "") else None
            r["run_index"] = int(r.get("run_index") or 0)
            r["is_cold"] = str(r.get("is_cold")).lower() == "true"
            r["ok"] = str(r.get("ok")).lower() == "true"
            rows.append(r)
    return rows


def _sort_prompt_ids(ids):
    return sorted(ids, key=lambda s: int(s) if str(s).isdigit() else 1_000_000)


def _build_context(rows, run_dir, meta):
    """Pre-compute everything the four lens renderers need from a CSV row list.

    Returns a dict with:
      per_cell:    {(prompt_id, model, device) -> {"cold": row|None, "warms": [row], "fail": row|None}}
                   Note: only the FIRST failure row per cell is retained in "fail".
                   Subsequent failures for the same cell are dropped.
      per_model:   {(model, device) -> aggregated dict with avg TTFA/RTF, peak mem/vram,
                    n_ok, n_fail, n_total}
      per_prompt:  {prompt_id -> [{model, device, ttfa_warm, rtf_warm, wav, wav_exists}
                    ranked by warm TTFA asc (fastest first), successful-cold rows only]}
      tldr_speed:  {"predefined": (model, device, rtf_warm, ttfa_warm) | None,
                    "cloning":    (model, device, rtf_warm, ttfa_warm) | None}
      prompts_seen, models_seen, devices_seen, runs_per_cell, meta, run_name, run_dir
    """
    cells = defaultdict(lambda: {"cold": None, "warms": [], "fail": None})
    for r in rows:
        key = (r["prompt_id"], r["model"], r["device"])
        if not r["ok"]:
            if cells[key]["fail"] is None:
                cells[key]["fail"] = r
        elif r["is_cold"]:
            cells[key]["cold"] = r
        else:
            cells[key]["warms"].append(r)

    prompts_seen = _sort_prompt_ids({r["prompt_id"] for r in rows})
    models_seen = sorted({r["model"] for r in rows})
    devices_seen = sorted({r["device"] for r in rows})
    # Intentionally caps fail at 1 per cell (matches the first-failure-wins above)
    # so the "N runs per cell" badge reflects warm-run count, not failure noise.
    runs_per_cell = max(
        (1 if c["cold"] else 0) + len(c["warms"]) + (1 if c["fail"] else 0)
        for c in cells.values()
    )

    def _rtf(r):
        a, g = r.get("audio_s"), r.get("gen_s")
        return (a / g) if (a and g) else None

    per_model = {}
    for (pid, model, dev), c in cells.items():
        key = (model, dev)
        per_model.setdefault(key, {
            "ttfa_cold": [], "ttfa_warm": [], "rtf_cold": [], "rtf_warm": [],
            "peak_mem": [], "peak_vram": [],
            "ok_prompts": set(), "fail_prompts": set(), "all_prompts": set(),
        })
        bucket = per_model[key]
        bucket["all_prompts"].add(pid)
        if c["cold"]:
            bucket["ok_prompts"].add(pid)
            bucket["ttfa_cold"].append(c["cold"]["ttfa_ms"])
            rc = _rtf(c["cold"])
            if rc is not None:
                bucket["rtf_cold"].append(rc)
            if c["cold"].get("peak_mem_mb") is not None:
                bucket["peak_mem"].append(c["cold"]["peak_mem_mb"])
            if c["cold"].get("peak_vram_mb") is not None:
                bucket["peak_vram"].append(c["cold"]["peak_vram_mb"])
            if c["warms"]:
                bucket["ttfa_warm"].extend(w["ttfa_ms"] for w in c["warms"])
                warm_rtfs = [v for v in (_rtf(w) for w in c["warms"]) if v is not None]
                bucket["rtf_warm"].extend(warm_rtfs)
        elif c["fail"]:
            bucket["fail_prompts"].add(pid)

    def _avg(xs):
        return (sum(xs) / len(xs)) if xs else None

    def _maxv(xs):
        return max(xs) if xs else None

    agg = {}
    for key, b in per_model.items():
        agg[key] = {
            "ttfa_cold": _avg(b["ttfa_cold"]),
            "ttfa_warm": _avg(b["ttfa_warm"]),
            "rtf_cold":  _avg(b["rtf_cold"]),
            "rtf_warm":  _avg(b["rtf_warm"]),
            "peak_mem":  _maxv(b["peak_mem"]),
            "peak_vram": _maxv(b["peak_vram"]),
            "n_ok":      len(b["ok_prompts"]),
            "n_fail":    len(b["fail_prompts"]),
            "n_total":   len(b["all_prompts"]),
        }

    per_prompt = {}
    for pid in prompts_seen:
        items = []
        for (p2, model, dev), c in cells.items():
            if p2 != pid:
                continue
            if not c["cold"]:
                continue
            cold = c["cold"]
            warm_ttfas = [w["ttfa_ms"] for w in c["warms"]]
            ttfa_warm = (sum(warm_ttfas) / len(warm_ttfas)) if warm_ttfas else None
            warm_rtfs = [v for v in (_rtf(w) for w in c["warms"]) if v is not None]
            rtf_warm = (sum(warm_rtfs) / len(warm_rtfs)) if warm_rtfs else None
            items.append({
                "model": model,
                "device": dev,
                "ttfa_warm": ttfa_warm,
                "rtf_warm": rtf_warm,
                "wav": f"{model}_{dev}_p{pid}.wav",
                "wav_exists": (run_dir / f"{model}_{dev}_p{pid}.wav").exists(),
            })
        # Sort by warm TTFA asc (fastest first); missing values sink to the bottom.
        items.sort(key=lambda it: (it["ttfa_warm"] is None,
                                   it["ttfa_warm"] or float("inf")))
        per_prompt[pid] = items

    def _pick_best_speed(kind):
        best = None
        for (model, dev), a in agg.items():
            if MODEL_KIND.get(model) != kind:
                continue
            if a["rtf_warm"] is None:
                continue
            if best is None or a["rtf_warm"] > best[2]:
                best = (model, dev, a["rtf_warm"], a["ttfa_warm"])
        return best

    return {
        "per_cell": cells,
        "per_model": agg,
        "per_prompt": per_prompt,
        "tldr_speed": {
            "predefined": _pick_best_speed("predefined"),
            "cloning":    _pick_best_speed("cloning"),
        },
        "prompts_seen": prompts_seen,
        "models_seen": models_seen,
        "speed_names": {m: _run_model_name(m, run_dir, meta, "speed", rows) for m in models_seen},
        "devices_seen": devices_seen,
        "runs_per_cell": runs_per_cell,
        "meta": meta,
        "run_name": run_dir.name,
        "run_dir": run_dir,
    }


def _render_lens_picker(ctx):
    """Render the per-rig landing card with three lens links."""
    meta = ctx["meta"]
    out = ['<!doctype html>',
           '<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
           f'<title>TTS Bench — {escape(ctx["run_name"])}</title>',
           STYLE,
           '</head><body>',
           CONTROLS,
           '<div class="nav"><a href="../index.html">← all runs</a></div>',
           f'<h1>TTS Bench — {escape(ctx["run_name"])}</h1>']
    if meta:
        out.append(f'<div class="meta"><strong>Rig:</strong> '
                   f'<code>{escape(meta.get("rig") or "?")}</code> — '
                   f'{escape(_rig_summary(meta))}</div>')
        if meta.get("label"):
            ref = meta.get("reference")
            ref_html = f' — ref <code>{escape(display_ref(ref))}</code>' if ref else ""
            out.append(f'<div class="meta"><strong>Label:</strong> '
                       f'{escape(display_ref(meta["label"]))}{ref_html}</div>')
    n_models = len(ctx["models_seen"])
    n_devices = len(ctx["devices_seen"])
    n_prompts = len(ctx["prompts_seen"])
    out.append(
        f'<div class="meta">{n_models} model(s) · '
        f'{n_devices} device(s) · '
        f'{n_prompts} prompt(s) · '
        f'{ctx["runs_per_cell"]} run(s) per cell</div>'
    )
    out.append('<div class="lens-grid">')
    out.append(
        '<div class="lens-card"><a href="speed.html">'
        '<h3>▶ Speed</h3>'
        f'<div class="desc">TTFA, RTFx, memory · {n_models} models · sortable</div>'
        '</a></div>'
    )
    out.append(
        '<div class="lens-card"><a href="samples.html">'
        '<h3>▶ Samples</h3>'
        '<div class="desc">By-prompt gallery · A/B every model</div>'
        '</a></div>'
    )
    out.append('</div>')
    out.append('<div class="meta">'
               '<a href="results.csv">results.csv</a> · '
               '<a href="meta.json">meta.json</a></div>')
    out.append(SCRIPT)
    out.append('</body></html>')
    return "\n".join(out)


_LENSES = (("speed", "Speed"), ("samples", "Samples"))

_READING_GUIDE = {
    "speed": (
        '<div class="reading-guide">'
        '<strong>TTFA</strong> = time to first audio (ms; lower is better). '
        '<strong>RTFx</strong> = realtime speed (× realtime; higher is better; e.g. 10× means '
        '10 sec of audio generated per 1 sec of compute). '
        '<strong>Cold</strong> = first run after process start; <strong>warm</strong> = subsequent runs.'
        '</div>'
    ),
    "samples": (
        '<div class="reading-guide">'
        'Each prompt section shows every model\'s audio output, ordered by '
        '<strong>warm TTFA</strong> (fastest first). '
        'Click any audio player to hear that model\'s rendering.'
        '</div>'
    ),
}


def _lens_nav(active):
    """Emit the nav strip with prev/next arrows + lens tabs + 'all runs' link.

    `active` is one of the slugs in _LENSES. Arrows are bounded — at the
    first lens the ← arrow renders disabled (no link); at the last lens
    the → arrow renders disabled. No wraparound, so the report tour ends
    at the natural edges instead of cycling infinitely.
    """
    slugs = [s for s, _ in _LENSES]
    labels = {s: l for s, l in _LENSES}
    idx = slugs.index(active)
    prev_slug = slugs[idx - 1] if idx > 0 else None
    next_slug = slugs[idx + 1] if idx < len(slugs) - 1 else None

    parts = ['<div class="nav"><span class="lens-tabs">']
    if prev_slug is not None:
        parts.append(
            f'<a class="lens-arrow" href="{prev_slug}.html" '
            f'title="Previous lens: {labels[prev_slug]}">← {labels[prev_slug]}</a>'
        )
    else:
        parts.append('<span class="lens-arrow lens-arrow-disabled">← </span>')
    for slug, label in _LENSES:
        cls = "lens-tab active" if slug == active else "lens-tab"
        parts.append(f'<a class="{cls}" href="{slug}.html">{label}</a>')
    if next_slug is not None:
        parts.append(
            f'<a class="lens-arrow" href="{next_slug}.html" '
            f'title="Next lens: {labels[next_slug]}">{labels[next_slug]} →</a>'
        )
    else:
        parts.append('<span class="lens-arrow lens-arrow-disabled"> →</span>')
    parts.append('</span> · <a href="../index.html">all runs</a></div>')
    return "".join(parts)


def _speed_table_html(ctx):
    """Return (table_html, rtf_warm_col_idx) for one run's speed view.

    Just the <table> (aggregated per model/device, no audio) — shared by the
    per-rig speed.html and the cross-rig speed hub on the published landing.
    The caller decides where to place it and whether to set window.__defaultSort
    (rtf_warm_col_idx is returned so the caller can default-sort by warm RTF)."""
    cols = ("Model", "Device", "TTFA cold", "TTFA warm",
            "RTFx cold", "RTFx warm", "Peak RAM", "Peak VRAM", "Size", "Released")
    num_cols = {"TTFA cold", "TTFA warm", "RTFx cold", "RTFx warm",
                "Peak RAM", "Peak VRAM"}
    rtf_warm_idx = cols.index("RTFx warm")
    out = ['<table><thead><tr>']
    for c in cols:
        cls = ' class="num"' if c in num_cols else ''
        out.append(f'<th{cls}>{c}</th>')
    out.append('</tr></thead><tbody>')

    # Sort rows by RTFx warm desc for stable origIdx ordering
    keys_sorted = sorted(
        ctx["per_model"].keys(),
        key=lambda k: (ctx["per_model"][k]["rtf_warm"] is None,
                       -(ctx["per_model"][k]["rtf_warm"] or 0))
    )
    for (model, dev) in keys_sorted:
        a = ctx["per_model"][(model, dev)]
        name = escape(ctx["speed_names"][model])
        row_id = f"speed-{model}-{dev}".lower().replace("/", "-")
        dev_class = f"dev-{dev}"
        n_ok = a["n_ok"]; n_total = a["n_total"]
        partial = (n_ok < n_total) and n_ok > 0
        partial_tag = (f' <span class="muted">({n_ok}/{n_total} ok)</span>'
                       if partial else "")
        if n_ok == 0:
            err_row = next(
                (c["fail"] for k, c in ctx["per_cell"].items()
                 if k[1] == model and k[2] == dev and c["fail"]),
                None,
            )
            err = (err_row.get("error") if err_row else "") or "no successful run"
            out.append(f'<tr id="{escape(row_id)}">'
                       f'<td>{name}</td>'
                       f'<td class="{dev_class}">{escape(dev)}</td>'
                       f'<td colspan="{len(cols)-2}" class="fail">{escape(_humanize_error(err))}</td>'
                       '</tr>')
            continue
        out.append(f'<tr id="{escape(row_id)}">')
        # data-name / data-metric feed the speed hub's bar chart (publish.SCORE_CHART_SCRIPT);
        # the device goes in the name because a model can have a cpu and a cuda row.
        out.append(f'<td data-name="{name} · {escape(dev)}">'
                   f'{name}{partial_tag}</td>'
                   f'<td class="{dev_class}">{escape(dev)}</td>')
        out.append(f'<td class="num"{_ds(a["ttfa_cold"])}>{_fmt_ttfa(a["ttfa_cold"])}</td>')
        out.append(f'<td class="num" data-metric="ttfa"{_ds(a["ttfa_warm"])}>'
                   f'{_fmt_ttfa(a["ttfa_warm"])}</td>')
        out.append(f'<td class="num"{_ds(a["rtf_cold"])}>{_fmt_rtf(a["rtf_cold"])}</td>')
        out.append(f'<td class="num" data-metric="rtf"{_ds(a["rtf_warm"])}>'
                   f'{_fmt_rtf(a["rtf_warm"])}</td>')
        out.append(f'<td class="num"{_ds(a["peak_mem"])}>{_fmt_mb(a["peak_mem"])}</td>')
        out.append(f'<td class="num"{_ds(a["peak_vram"])}>{_fmt_mb(a["peak_vram"])}</td>')
        out.append(_size_td(model))
        out.append(_release_td(model))
        out.append('</tr>')
    out.append('</tbody></table>')
    return "".join(out), rtf_warm_idx


def _render_speed(ctx):
    """Render speed.html — aggregated per (model, device), no audio."""
    meta = ctx["meta"]
    has_ref = bool((meta or {}).get("reference"))
    out = ['<!doctype html>',
           '<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
           f'<title>TTS Bench — Speed — {escape(ctx["run_name"])}</title>',
           STYLE,
           '</head><body>',
           CONTROLS,
           _lens_nav("speed"),
           f'<h1>TTS Bench — Speed — {escape(ctx["run_name"])}</h1>']
    if meta:
        out.append(f'<div class="meta"><strong>Rig:</strong> '
                   f'<code>{escape(meta.get("rig") or "?")}</code> — '
                   f'{escape(_rig_summary(meta))}</div>')
        if meta.get("label"):
            ref = meta.get("reference")
            ref_html = f' — ref <code>{escape(display_ref(ref))}</code>' if ref else ""
            out.append(f'<div class="meta"><strong>Label:</strong> '
                       f'{escape(display_ref(meta["label"]))}{ref_html}</div>')

    out.append(_READING_GUIDE["speed"])

    # TLDR
    out.append('<div class="tldr"><h2>Speed winners</h2>')
    tldr = ctx["tldr_speed"]
    def _fmt_tldr(entry, label):
        if not entry:
            return f'<p>{label}: <span class="muted">no data</span></p>'
        model, dev, rtf, ttfa = entry
        return (f'<p>{label}: <strong>{escape(ctx["speed_names"][model])}</strong> ({escape(dev)}) — '
                f'{_fmt_rtf(rtf)} warm RTFx, {_fmt_ttfa(ttfa)} warm TTFA</p>')
    if has_ref:
        # Cloning-only run; collapse to single line
        best = tldr["cloning"] or tldr["predefined"]
        out.append(_fmt_tldr(best, "Fastest (this cloning run)"))
    else:
        out.append(_fmt_tldr(tldr["predefined"], "Fastest predefined-voice"))
        out.append(_fmt_tldr(tldr["cloning"],    "Fastest cloning-capable"))
    out.append('</div>')

    # Table (shared builder — same markup the cross-rig speed hub uses)
    table_html, rtf_warm_idx = _speed_table_html(ctx)
    out.append(table_html)

    # Default sort: RTFx warm desc
    out.append(f'<script>window.__defaultSort = {{colIdx: {rtf_warm_idx}, dir: -1}};</script>')
    out.append(SCRIPT)
    out.append('</body></html>')
    return "\n".join(out)


def _render_samples(ctx):
    """Render samples.html — by-prompt gallery, successful rows only, ordered by warm TTFA."""
    meta = ctx["meta"]
    names = {m: _run_model_name(m, ctx["run_dir"], meta, "audio") for m in ctx["models_seen"]}
    prompts = ctx["prompts_seen"]
    out = ['<!doctype html>',
           '<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
           f'<title>TTS Bench — Samples — {escape(ctx["run_name"])}</title>',
           STYLE,
           '</head><body>',
           CONTROLS,
           _lens_nav("samples"),
           f'<h1>TTS Bench — Samples — {escape(ctx["run_name"])}</h1>']
    if meta:
        out.append(f'<div class="meta"><strong>Rig:</strong> '
                   f'<code>{escape(meta.get("rig") or "?")}</code> — '
                   f'{escape(_rig_summary(meta))}</div>')
        if meta.get("label"):
            ref = meta.get("reference")
            ref_html = f' — ref <code>{escape(display_ref(ref))}</code>' if ref else ""
            out.append(f'<div class="meta"><strong>Label:</strong> '
                       f'{escape(display_ref(meta["label"]))}{ref_html}</div>')
    rank_basis = "warm TTFA (fastest first)"
    out.append(f'<div class="meta">{len(prompts)} prompt(s) · '
               f'one section per prompt · all models ranked by {rank_basis} within each</div>')

    out.append(_READING_GUIDE["samples"])

    # Reference-voice player for cloning runs: each model in the table below
    # is trying to imitate this voice, so the listener needs to hear it to
    # judge fidelity. publish.py copies the source wav into the slug dir as
    # `_reference.wav`; if absent (older runs / non-cloning runs) we skip.
    ref_meta = (meta or {}).get("reference") if meta else None
    if ref_meta and (ctx["run_dir"] / "_reference.wav").exists():
        out.append(
            '<div class="prompt" style="border-left: 3px solid var(--accent);">'
            '<h2>Reference voice</h2>'
            f'<div class="meta">Each model below was given this clip + transcript as the voice to imitate. '
            f'Source: <code>{escape(display_ref(ref_meta))}</code></div>'
            '<audio controls preload="metadata" src="_reference.wav" '
            'style="width: 100%; max-width: 480px;"></audio>'
            '</div>'
        )

    if len(prompts) > 3:
        out.append('<nav class="prompt-jumper">Jump to: ')
        out.append(" · ".join(f'<a href="#p{escape(pid)}">P{escape(pid)}</a>' for pid in prompts))
        out.append('</nav>')

    cols = ("Rank", "Model", "Device", "TTFA warm", "Audio")
    num_cols = {"Rank", "TTFA warm"}
    for pid in prompts:
        # Samples only lists clips we can actually play. A successful row normally
        # ships its cold-run wav; a speed-only model (e.g. kokoro_mlx, benched for
        # timing but publishing no Mac clip) lands here with no wav — skip it rather
        # than render a dead "missing" row.
        items = [it for it in ctx["per_prompt"].get(pid, []) if it.get("wav_exists")]
        out.append(f'<div class="prompt" id="p{escape(pid)}"><h2>Prompt {escape(pid)}</h2>')
        ptext = PROMPT_INFO.get(pid)
        if ptext:
            lang, text = ptext
            out.append(f'<span class="prompt-text"><span class="lang">[{escape(lang)}]</span>'
                       f'"{escape(text)}"</span>')
        if not items:
            out.append('<div class="meta">No successful samples for this prompt.</div></div>')
            continue
        out.append('<table><thead><tr>')
        for c in cols:
            cls = ' class="num"' if c in num_cols else ''
            out.append(f'<th{cls}>{c}</th>')
        out.append('</tr></thead><tbody>')
        for rank, it in enumerate(items, 1):
            row_id = f"sample-p{pid}-{it['model']}-{it['device']}".lower().replace("/", "-")
            dev_class = f"dev-{it['device']}"
            audio_html = (
                f'<audio controls preload="none" src="{escape(it["wav"])}"></audio>'
                if it["wav_exists"] else '<span class="muted">missing</span>'
            )
            out.append(f'<tr id="{escape(row_id)}">')
            out.append(f'<td class="num" data-sort="{rank}">{rank}</td>')
            out.append(f'<td>{escape(names[it["model"]])}</td>')
            out.append(f'<td class="{dev_class}">{escape(it["device"])}</td>')
            out.append(f'<td class="num pill"{_ds(it["ttfa_warm"])}>{_fmt_ttfa(it["ttfa_warm"])}</td>')
            out.append(f'<td>{audio_html}</td>')
            out.append('</tr>')
        out.append('</tbody></table></div>')

    out.append(SCRIPT)
    out.append('</body></html>')
    return "\n".join(out)


def build_report(run_dir: Path) -> Path:
    """Emit index.html + speed.html + samples.html from results.csv.
    Returns the path to index.html (the lens picker)."""
    csv_path = run_dir / "results.csv"
    if not csv_path.exists():
        raise SystemExit(f"No results.csv in {run_dir}")
    rows = _read_csv(csv_path)
    if not rows:
        raise SystemExit(f"Empty results.csv in {run_dir}")

    meta = _read_meta(run_dir)
    ctx = _build_context(rows, run_dir, meta)

    (run_dir / "index.html").write_text(_render_lens_picker(ctx), encoding="utf-8")
    (run_dir / "speed.html").write_text(_render_speed(ctx), encoding="utf-8")
    # NAQ left the harness — drop any quality.html left over from an older run.
    (run_dir / "quality.html").unlink(missing_ok=True)
    (run_dir / "samples.html").write_text(_render_samples(ctx), encoding="utf-8")

    # Legacy report.html — emit a small redirect stub so any external link still works.
    legacy = run_dir / "report.html"
    legacy.write_text(
        '<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
        '<meta http-equiv="refresh" content="0; url=index.html">'
        '<title>Redirecting…</title></head>'
        '<body><a href="index.html">Lens picker</a></body></html>',
        encoding="utf-8",
    )
    return run_dir / "index.html"


BENCH_CSV_COLUMNS = {"prompt_id", "model", "device", "ok"}


def _is_bench_csv(csv_path) -> bool:
    """False for a missing CSV or one whose readable header lacks bench.py's columns (an older
    scripts/spanish_longform.py run wrote such a results.csv). A CSV that exists but cannot be opened or decoded counts as a
    bench CSV, so the per-run handlers still see it and warn, as they did before this check."""
    try:
        with open(csv_path, newline="", encoding="utf-8") as f:
            header = next(csv.reader(f), [])
    except FileNotFoundError:
        return False
    except (OSError, UnicodeError, csv.Error):  # unreadable (permissions, bad encoding): let the handlers warn
        return True
    return BENCH_CSV_COLUMNS.issubset(header)


def build_index() -> Path:
    if not RESULTS.exists():
        raise SystemExit(f"No results dir at {RESULTS}")

    runs = []
    for d in sorted(RESULTS.iterdir(), reverse=True):
        if not d.is_dir():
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
           '<title>TTS Bench — All Runs</title>',
           STYLE,
           '</head><body>',
           CONTROLS,
           '<h1>TTS Bench — All Runs</h1>',
           f'<div class="meta">{len(runs)} run(s) with <code>results.csv</code></div>',
           '<table><thead><tr>']
    num_cols = {"Prompts", "Rows", "OK"}
    for col in ("Run", "Label", "Rig", "Models", "Devices", "Prompts", "Rows", "OK", "Report"):
        cls = ' class="num"' if col in num_cols else ''
        out.append(f'<th{cls}>{col}</th>')
    out.append('</tr></thead><tbody>')

    for r in runs:
        models = (", ".join(r["models"])
                  if len(r["models"]) <= 5
                  else f"{len(r['models'])} models")
        if r["has_index"]:
            parts = [f'<a href="{escape(r["name"])}/speed.html">speed</a>']
            parts.append(f'<a href="{escape(r["name"])}/samples.html">samples</a>')
            link = " · ".join(parts)
        elif (RESULTS / r["name"] / "report.html").exists():
            link = f'<a href="{escape(r["name"])}/report.html">view (legacy)</a>'
        else:
            link = '<span class="muted">no report</span>'
        rig_cell = (f'<code title="{escape(r["rig_full"])}">{escape(r["rig"])}</code>'
                    if r["rig"] else '<span class="muted">—</span>')
        label_cell = (escape(display_ref(r["label"]))
                      if r["label"]
                      else '<span class="muted">—</span>')
        out.append('<tr>')
        if r["has_index"]:
            out.append(f"<td><a href='{escape(r['name'])}/index.html'>{escape(r['name'])}</a></td>")
        else:
            out.append(f"<td>{escape(r['name'])}</td>")
        out.append(f"<td>{label_cell}</td>")
        out.append(f"<td>{rig_cell}</td>")
        out.append(f"<td{_ds(len(r['models']))}>{escape(models)}</td>")
        out.append(f"<td>{escape(', '.join(r['devices']))}</td>")
        out.append(f"<td class='num'{_ds(len(r['prompts']))}>{len(r['prompts'])}</td>")
        out.append(f"<td class='num'{_ds(r['rows'])}>{r['rows']}</td>")
        out.append(f"<td class='num'{_ds(r['ok'])}>{r['ok']}/{r['rows']}</td>")
        out.append(f'<td>{link}</td>')
        out.append('</tr>')
    out.append('</tbody></table>')
    out.append(SCRIPT)
    out.append('</body></html>')

    index_path = RESULTS / "index.html"
    index_path.write_text("\n".join(out), encoding="utf-8")
    return index_path


def main() -> int:
    p = argparse.ArgumentParser(description="Generate HTML reports from bench.py CSVs.")
    p.add_argument("run_dir", nargs="?", help="Results subdir (e.g. results/2026-05-23_1409).")
    p.add_argument("--index", action="store_true", help="Build only results/index.html.")
    p.add_argument("--all", action="store_true", help="Regenerate report.html for every run + index.")
    p.add_argument("--open", action="store_true", help="Open the generated HTML in a browser.")
    args = p.parse_args()

    if args.all:
        for d in sorted(RESULTS.iterdir(), reverse=True):
            if not d.is_dir() or not _is_bench_csv(d / "results.csv"):
                continue
            html = build_report(d)
            print(f"  wrote {html.relative_to(REPO)} (+ 3 lens pages)")
        idx = build_index()
        print(f"wrote {idx.relative_to(REPO)}")
        if args.open:
            webbrowser.open(idx.as_uri())
        return 0

    if args.index:
        idx = build_index()
        print(f"wrote {idx.relative_to(REPO)}")
        if args.open:
            webbrowser.open(idx.as_uri())
        return 0

    if not args.run_dir:
        p.error("Provide a run dir, --index, or --all.")
    run_dir = Path(args.run_dir)
    if not run_dir.is_absolute():
        run_dir = REPO / args.run_dir
    if not run_dir.exists():
        raise SystemExit(f"Not found: {run_dir}")

    html = build_report(run_dir)
    print(f"wrote {html.relative_to(REPO)} (+ speed.html, samples.html)")
    build_index()
    if args.open:
        webbrowser.open(html.as_uri())
    return 0


if __name__ == "__main__":
    sys.exit(main())
