#!/usr/bin/env bash
# Install model venvs on macOS / Linux. Idempotent — re-runs skip already-installed venvs.

cd "$(dirname "${BASH_SOURCE[0]}")"

cyan()   { printf '\033[36m%s\033[0m\n' "$*"; }
green()  { printf '\033[32m%s\033[0m\n' "$*"; }
red()    { printf '\033[31m%s\033[0m\n' "$*"; }
yellow() { printf '\033[33m%s\033[0m\n' "$*"; }
die()    { red "FAILED: $*"; exit 1; }

# Optional model filter: ./install.sh [slug ...] installs ONLY the named stanzas.
# Slugs are the venvs/<slug> dir names (kokoro, miso, f5tts, ...); `scoring` and
# `scoring_sim` select the objective-metrics venvs. No args = install everything.
# bench.py skips models whose venv is absent, so a partial install benches fine.
WANTED=("$@")
want() {
    [ ${#WANTED[@]} -eq 0 ] && return 0
    local m; for m in "${WANTED[@]}"; do [ "$m" = "$1" ] && return 0; done
    return 1
}

# --- Reference voices (default cloning voices; gitignored, fetched from upstream) ---
# Several cloning runners (neutts, f5tts, indextts, qwentts, mars5) fall back to a shared
# default reference voice in reference/ when --reference is omitted. These wavs are gitignored,
# so a fresh clone has none — fetch the canonical neutts-air samples here.
echo; cyan "=== Reference voices ==="
mkdir -p reference
NEUTTS_SAMPLES="https://raw.githubusercontent.com/neuphonic/neutts-air/main/samples"
fetch_ref() {  # fetch_ref <stem>: download reference/<stem>.{wav,txt} unless already present
    local stem="$1"
    if [ -f "reference/${stem}.wav" ] && [ -f "reference/${stem}.txt" ]; then
        echo "reference/${stem}: already present"; return 0
    fi
    if curl -fsSL -o "reference/${stem}.wav" "${NEUTTS_SAMPLES}/${stem}.wav" \
       && curl -fsSL -o "reference/${stem}.txt" "${NEUTTS_SAMPLES}/${stem}.txt"; then
        green "reference/${stem}: fetched"
    else
        rm -f "reference/${stem}.wav" "reference/${stem}.txt"
        yellow "reference/${stem}: fetch failed — cloning cells for this voice will be skipped"
    fi
}
fetch_ref jo        # English default voice (neutts, f5tts, indextts, qwentts, qwentts_fast)
fetch_ref juliette  # French default voice (neutts-fr, f5tts-fr, mars5)
# chris_hemsworth_15s.{wav,txt}: a ~15s English clip used as the default voice by vibevoice and
# zipvoice (and as the NAQ self-test's real-speech reference). Not redistributable here — drop a
# clean ~15s English wav + matching transcript at reference/chris_hemsworth_15s.{wav,txt} to bench
# those two models' default voice. Without it they are skipped, not failed.
if [ ! -f reference/chris_hemsworth_15s.wav ]; then
    yellow "reference/chris_hemsworth_15s.wav missing — vibevoice & zipvoice default-voice cells need it (+ .txt)"
fi

# --- Pocket-TTS ---
echo; cyan "=== Pocket-TTS ==="
if ! want pocket; then echo "pocket: skipped (not in install filter)"
elif ! { [ -x venvs/pocket/bin/python ] && venvs/pocket/bin/python -c "import importlib.resources as r, pocket_tts; assert 'db04f0e653473e5c7333c69686ac92b7460b0c1d' in (r.files('pocket_tts') / 'config' / 'english_18m_2026-10.yaml').read_text(encoding='utf-8')" 2>/dev/null; }; then
    [ -x venvs/pocket/bin/python ] || uv venv venvs/pocket --python 3.11 || die "uv venv pocket"
    if [ ! -d venvs/pocket/src ]; then
        # Pinned: an unpinned clone silently drifted the live row from v2.1.0 to
        # whatever HEAD was on install day. v3.1.0 sets default_temperature 0.3
        # (v2.1.0 fell back to 0.7); v4.0.0 re-points `english` to a new checkpoint
        # and retrains fr/es; v4.0.1 fixes sub-20m models (english_18m_2026-10
        # @db04f0e6) and Windows UTF-8 config loading without changing english_2026-09_2/fr/es.
        git clone --branch v4.0.1 --depth 1 https://github.com/kyutai-labs/pocket-tts venvs/pocket/src \
            || die "git clone pocket-tts"
    else
        git -C venvs/pocket/src fetch --depth 1 origin tag v4.0.1 || die "git fetch pocket-tts v4.0.1"
        git -C venvs/pocket/src checkout v4.0.1 || die "git checkout pocket-tts v4.0.1"
    fi
    uv pip install --python venvs/pocket/bin/python -e venvs/pocket/src \
        || die "uv pip install pocket-tts"
    uv pip install --python venvs/pocket/bin/python soundfile numpy \
        || die "uv pip install pocket deps"
    green "pocket: ok"
else
    echo "pocket: already installed"
fi

# --- VelvetVoice (Pocket-TTS 18M/7M runtime + LavaSR v2 48kHz) ---
echo; cyan "=== VelvetVoice (Pocket-TTS 18M/7M runtime + LavaSR v2 48kHz) ==="
if ! want velvet; then echo "velvet: skipped (not in install filter)"
elif ! { [ -x venvs/velvet/bin/python ] && venvs/velvet/bin/python -c "import velvet_tts, vocos, soundfile, torch, torchaudio; from torchaudio.transforms import Resample" 2>/dev/null; }; then
    [ -x venvs/velvet/bin/python ] || uv venv venvs/velvet --python 3.12 || die "uv venv velvet"
    # PyPI torch on Linux is already CUDA-enabled.
    uv pip install --python venvs/velvet/bin/python \
        "velvet_tts @ git+https://github.com/ysharma3501/VelvetVoice.git@5207936520146cd2501cfb238fc994652a57f8fc" \
        soundfile numpy \
        || die "uv pip install velvet_tts"
    green "velvet: ok (Pocket-TTS 18M/7M + LavaSR v2 48kHz, weights auto-download from HF on first use)"
else
    echo "velvet: already installed"
fi

# --- VoXtream3 (full-stream multilingual zero-shot cloner, 24kHz Mimi, CUDA + CPU GGUF) ---
echo; cyan "=== VoXtream3 (full-stream multilingual zero-shot cloner, 24kHz Mimi) ==="
REDIMNET2_COMMIT="c5bbe0b76e37df698c403f8844e41304ceab6307"
if ! want voxtream; then echo "voxtream: skipped (not in install filter)"
elif ! { command -v espeak-ng >/dev/null 2>&1 || command -v espeak >/dev/null 2>&1; }; then
    die "voxtream needs espeak-ng on PATH: apt install espeak-ng / brew install espeak-ng"
elif ! { [ -x venvs/voxtream/bin/python ] && [ -f venvs/voxtream/redimnet2/redimnet2/redimnet2.py ] && [ "$(git -C venvs/voxtream/redimnet2 rev-parse HEAD 2>/dev/null)" = "$REDIMNET2_COMMIT" ] && venvs/voxtream/bin/python -c "import importlib.metadata as m, voxtream, torch, torchaudio, llama_cpp, soundfile, espeakng_loader; assert m.version('voxtream') == '0.3.0'" 2>/dev/null; }; then
    # Python 3.12 required (renikud-onnx>=0.1.1 fails resolution on 3.11).
    # Requires system espeak-ng (`apt install espeak-ng` on Debian/Ubuntu, `brew install espeak-ng` on macOS).
    [ -x venvs/voxtream/bin/python ] || uv venv venvs/voxtream --python 3.12 || die "uv venv voxtream"
    LLAMA_CPP_PKG="llama-cpp-python==0.3.38"
    if [ "$(uname -s)" = "Linux" ] && [ "$(uname -m)" = "x86_64" ]; then
        LLAMA_CPP_PKG="https://github.com/abetlen/llama-cpp-python/releases/download/v0.3.38/llama_cpp_python-0.3.38-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl"
    elif [ "$(uname -s)" = "Darwin" ] && [ "$(uname -m)" = "arm64" ]; then
        LLAMA_CPP_PKG="https://github.com/abetlen/llama-cpp-python/releases/download/v0.3.38/llama_cpp_python-0.3.38-py3-none-macosx_11_0_arm64.whl"
    fi
    # PyPI torch on Linux already ships CUDA + matching triton.
    uv pip install --python venvs/voxtream/bin/python \
        "$LLAMA_CPP_PKG" "voxtream==0.3.0" psutil \
        || die "uv pip install voxtream"
    if [ ! -d venvs/voxtream/redimnet2/.git ]; then
        rm -rf venvs/voxtream/redimnet2
        git clone -q https://github.com/PalabraAI/redimnet2 venvs/voxtream/redimnet2 \
            || die "git clone redimnet2"
    fi
    if [ "$(git -C venvs/voxtream/redimnet2 rev-parse HEAD 2>/dev/null)" != "$REDIMNET2_COMMIT" ]; then
        git -C venvs/voxtream/redimnet2 fetch -q origin || die "git fetch redimnet2"
        git -C venvs/voxtream/redimnet2 checkout -q "$REDIMNET2_COMMIT" || die "git checkout redimnet2"
    fi
    [ -f venvs/voxtream/redimnet2/redimnet2/redimnet2.py ] || die "voxtream: redimnet2 missing"
    [ "$(git -C venvs/voxtream/redimnet2 rev-parse HEAD 2>/dev/null)" = "$REDIMNET2_COMMIT" ] || die "voxtream: redimnet2 commit mismatch"
    venvs/voxtream/bin/python -c "import importlib.metadata as m, voxtream, torch, torchaudio, llama_cpp, soundfile, espeakng_loader; assert m.version('voxtream') == '0.3.0'" \
        || die "voxtream: import verify failed"
    { command -v espeak-ng >/dev/null 2>&1 || command -v espeak >/dev/null 2>&1; } \
        || die "voxtream needs espeak-ng on PATH"
    green "voxtream: ok (herimor/voxtream3 + Mimi + ReDimNet2 weights auto-download on first use)"
else
    echo "voxtream: already installed"
fi

# --- NeuTTS (Air + Nano share this venv) ---
echo; cyan "=== NeuTTS (Air + Nano share this venv) ==="
if ! want neutts; then echo "neutts: skipped (not in install filter)"
elif [ ! -x venvs/neutts/bin/python ]; then
    uv venv venvs/neutts --python 3.11 || die "uv venv neutts"
    # Pinned: 2.0.0 drops torch and the codec from the base install, which breaks Air/Nano.
    if ! uv pip install --python venvs/neutts/bin/python "neutts==1.2.1"; then
        yellow "PyPI install failed, cloning from GitHub..."
        if [ ! -d venvs/neutts/src ]; then
            git clone https://github.com/neuphonic/neutts venvs/neutts/src \
                || die "git clone neutts"
        fi
        uv pip install --python venvs/neutts/bin/python -e venvs/neutts/src \
            || die "uv pip install neutts source"
    fi
    uv pip install --python venvs/neutts/bin/python torch soundfile numpy llama-cpp-python \
        || die "uv pip install neutts deps"
    green "neutts: ok"
else
    echo "neutts: already installed"
fi

# --- NeuTTS Mini 1 (native CPU engine, no torch) ---
echo; cyan "=== NeuTTS Mini 1 (native CPU engine, no torch) ==="
if ! want neutts_mini; then echo "neutts_mini: skipped (not in install filter)"
elif [ ! -x venvs/neutts_mini/bin/python ]; then
    # Separate from venvs/neutts: 2.x has the Mini engine but moves Air/Nano's torch deps to an extra.
    uv venv venvs/neutts_mini --python 3.11 || die "uv venv neutts_mini"
    uv pip install --python venvs/neutts_mini/bin/python "neutts==2.0.0" soundfile numpy psutil \
        || die "uv pip install neutts_mini"
    green "neutts_mini: ok (gated weights: accept the terms at huggingface.co/neuphonic/neutts-mini-1, then hf auth login)"
else
    echo "neutts_mini: already installed"
fi

# --- LuxTTS (should install cleanly on macOS — piper-phonemize has macOS wheels) ---
echo; cyan "=== LuxTTS ==="
if ! want luxtts; then echo "luxtts: skipped (not in install filter)"
elif [ ! -x venvs/luxtts/bin/python ]; then
    uv venv venvs/luxtts --python 3.11 || die "uv venv luxtts"
    if ! uv pip install --python venvs/luxtts/bin/python luxtts; then
        yellow "PyPI install failed, cloning from GitHub..."
        if [ ! -d venvs/luxtts/src ]; then
            git clone https://github.com/ysharma3501/LuxTTS venvs/luxtts/src \
                || die "git clone LuxTTS"
        fi
        uv pip install --python venvs/luxtts/bin/python -e venvs/luxtts/src \
            || die "uv pip install luxtts source"
    fi
    uv pip install --python venvs/luxtts/bin/python torch soundfile numpy \
        || die "uv pip install luxtts deps"
    green "luxtts: ok"
else
    echo "luxtts: already installed"
fi

# --- Kokoro-82M ---
echo; cyan "=== Kokoro-82M ==="
if ! want kokoro; then echo "kokoro: skipped (not in install filter)"
elif [ ! -x venvs/kokoro/bin/python ]; then
    uv venv venvs/kokoro --python 3.11 || die "uv venv kokoro"
    uv pip install --python venvs/kokoro/bin/python kokoro soundfile numpy \
        || die "uv pip install kokoro"
    # misaki (Kokoro's tokenizer) auto-downloads spaCy en_core_web_sm via spacy.cli.download()
    # which shells out to pip. uv venvs have no pip, so pre-install the model wheel directly.
    uv pip install --python venvs/kokoro/bin/python \
        https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl \
        || die "spacy en_core_web_sm install"
    green "kokoro: ok"
else
    echo "kokoro: already installed"
fi

# --- Kokoro-82M (MLX / Apple Silicon) ---
# Same weights + voices as kokoro, but generation runs on Apple's MLX (mlx-audio)
# instead of PyTorch-MPS — a speed-only twin so the Mac board shows MLX vs MPS.
# Apple-Silicon only: mlx ships no CUDA/Linux wheel, so skip off Darwin.
echo; cyan "=== Kokoro-82M (MLX) ==="
if ! want kokoro_mlx; then echo "kokoro_mlx: skipped (not in install filter)"
elif [ "$(uname)" != "Darwin" ]; then
    echo "kokoro_mlx: skipped (MLX is Apple-Silicon only; no CUDA/Linux wheel)"
elif [ ! -x venvs/kokoro_mlx/bin/python ]; then
    uv venv venvs/kokoro_mlx --python 3.12 || die "uv venv kokoro_mlx"
    # misaki[en] pulls num2words; mlx-audio's Kokoro G2P imports misaki.en. psutil
    # feeds the runner's peak-RSS column (parity with the torch runners).
    uv pip install --python venvs/kokoro_mlx/bin/python \
        mlx-audio "misaki[en]" num2words soundfile numpy psutil \
        || die "uv pip install kokoro_mlx"
    # Same uv-venv-has-no-pip gotcha as kokoro: pre-install the spaCy model wheel
    # so misaki.en doesn't try to spacy.cli.download() it at runtime.
    uv pip install --python venvs/kokoro_mlx/bin/python \
        https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl \
        || die "spacy en_core_web_sm install (kokoro_mlx)"
    green "kokoro_mlx: ok"
else
    echo "kokoro_mlx: already installed"
fi

# --- KittenTTS ---
echo; cyan "=== KittenTTS ==="
if ! want kittentts; then echo "kittentts: skipped (not in install filter)"
elif [ ! -x venvs/kittentts/bin/python ]; then
    uv venv venvs/kittentts --python 3.11 || die "uv venv kittentts"
    uv pip install --python venvs/kittentts/bin/python kittentts espeakng-loader soundfile numpy \
        || die "uv pip install kittentts"
    green "kittentts: ok"
else
    echo "kittentts: already installed"
fi

# --- KittenTTS Nano 0.8 (own venv; same package name as Nano 0.1) ---
echo; cyan "=== KittenTTS Nano 0.8 ==="
if ! want kittentts08; then echo "kittentts08: skipped (not in install filter)"
elif [ ! -x venvs/kittentts08/bin/python ]; then
    uv venv venvs/kittentts08 --python 3.11 || die "uv venv kittentts08"
    # Nano 0.8 ships as a GitHub release wheel; PyPI `kittentts` stops at 0.1.3.
    uv pip install --python venvs/kittentts08/bin/python \
        "kittentts @ https://github.com/KittenML/KittenTTS/releases/download/0.8.1/kittentts-0.8.1-py3-none-any.whl" \
        espeakng-loader soundfile numpy psutil \
        || die "uv pip install kittentts 0.8.1"
    green "kittentts08: ok"
else
    echo "kittentts08: already installed"
fi

# --- KittenTTS 2 (torch engine) ---
echo; cyan "=== KittenTTS 2 (kittenml) ==="
if ! want kittentts2; then echo "kittentts2: skipped (not in install filter)"
elif [ ! -x venvs/kittentts2/bin/python ]; then
    uv venv venvs/kittentts2 --python 3.11 || die "uv venv kittentts2"
    # PyPI torch is CUDA-enabled on Linux, so no separate cu128 step.
    uv pip install --python venvs/kittentts2/bin/python "kittenml==0.9.6" "transformers==5.20.2" psutil \
        || die "uv pip install kittenml"
    green "kittentts2: ok"
else
    echo "kittentts2: already installed"
fi

# --- KittenTTS 2 C++ (llama.cpp fork, CPU-only, presets only) ---
echo; cyan "=== KittenTTS 2 C++ (kitten_tts_cpp) ==="
if ! want kittentts2_cpp; then echo "kittentts2_cpp: skipped (not in install filter)"
elif [ ! -x venvs/kittentts2_cpp/bin/python ]; then
    uv venv venvs/kittentts2_cpp --python 3.11 || die "uv venv kittentts2_cpp"
    uv pip install --python venvs/kittentts2_cpp/bin/python "kitten_tts_cpp==0.2.0" psutil \
        || die "uv pip install kitten_tts_cpp"
    green "kittentts2_cpp: ok"
else
    echo "kittentts2_cpp: already installed"
fi

# --- Piper ---
echo; cyan "=== Piper ==="
if ! want piper; then echo "piper: skipped (not in install filter)"
elif [ ! -x venvs/piper/bin/python ]; then
    uv venv venvs/piper --python 3.11 || die "uv venv piper"
    uv pip install --python venvs/piper/bin/python piper-tts soundfile numpy \
        || die "uv pip install piper-tts"
    green "piper: ok (voices auto-download on first use to ~/.cache/piper-voices)"
else
    echo "piper: already installed"
fi

# --- sanoTTS ---
echo; cyan "=== sanoTTS ==="
if ! want sanotts; then echo "sanotts: skipped (not in install filter)"
elif [ ! -x venvs/sanotts/bin/python ]; then
    uv venv venvs/sanotts --python 3.11 || die "uv venv sanotts"
    # Voice packs download on first use into ~/.cache/sanotts/.
    uv pip install --python venvs/sanotts/bin/python "sanotts[espeak]==0.5.0" soundfile numpy psutil \
        || die "uv pip install sanotts"
    green "sanotts: ok"
else
    echo "sanotts: already installed"
fi

# --- Paradee-8M v1.3 + PiVo-1.4M ---
echo; cyan "=== Flock Speech 0.2.3 (Junco + Goldfinch, ONNX CPU) ==="
if ! want flockspeech; then echo "flockspeech: skipped (not in install filter)"
elif [ ! -x venvs/flockspeech/bin/python ]; then
    uv venv venvs/flockspeech --python 3.11 || die "uv venv flockspeech"
    uv pip install --python venvs/flockspeech/bin/python "flockspeech==0.2.3" soundfile psutil || die "uv pip install flockspeech"
    green "flockspeech: ok"
else
    echo "flockspeech: already installed"
fi

echo; cyan "=== Paradee-8M v1.3 + PiVo-1.4M ==="
if ! want paradee; then echo "paradee: skipped (not in install filter)"
elif [ ! -x venvs/paradee/bin/python ]; then
    # misaki 0.9.x needs Python < 3.13; en_core_web_sm up front (uv venvs have no pip).
    uv venv venvs/paradee --python 3.11 || die "uv venv paradee"
    uv pip install --python venvs/paradee/bin/python         "paradee @ git+https://github.com/sahilmahendrakar/paradee@af5ca1a17daad860d1aea60510d93d8dbd1d7b6f"         "en_core_web_sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"         soundfile psutil || die "uv pip install paradee"
    green "paradee: ok"
else
    echo "paradee: already installed"
fi
if ! want pivo; then echo "pivo: skipped (not in install filter)"
elif [ ! -x venvs/pivo/bin/python ]; then
    # No pip package: the runner snapshot-downloads the HF repo at a pinned revision.
    uv venv venvs/pivo --python 3.11 || die "uv venv pivo"
    uv pip install --python venvs/pivo/bin/python "numpy>=1.26,<3" "onnxruntime>=1.20,<2" soundfile psutil "huggingface-hub>=0.36"         || die "uv pip install pivo deps"
    green "pivo: ok"
else
    echo "pivo: already installed"
fi

# --- Chotu-TTS v0.3 (ONNX Runtime CPU, no torch) ---
echo; cyan "=== Chotu-TTS v0.3 (ONNX Runtime CPU, no torch) ==="
if ! want chotu; then echo "chotu: skipped (not in install filter)"
elif [ ! -x venvs/chotu/bin/python ]; then
    # misaki 0.9.x needs Python < 3.13; omit misaki[en] so spacy-curated-transformers
    # does not pull torch; install en_core_web_sm up front (uv venvs have no pip).
    uv venv venvs/chotu --python 3.11 || die "uv venv chotu"
    uv pip install --python venvs/chotu/bin/python \
        "numpy>=1.26,<3" "onnxruntime>=1.20,<2" "misaki>=0.9.4,<1" "spacy>=3.7" \
        "num2words>=0.5.14" "phonemizer-fork>=3.3" "espeakng-loader>=0.2.4" \
        "en_core_web_sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl" \
        soundfile psutil "huggingface-hub>=0.36" \
        || die "uv pip install chotu deps"
    green "chotu: ok"
else
    echo "chotu: already installed"
fi

# --- Scylla's Band ---
echo; cyan "=== Scylla's Band ==="
if ! want scyllasband; then echo "scyllasband: skipped (not in install filter)"
elif [ ! -x venvs/scyllasband/bin/python ]; then
    uv venv venvs/scyllasband --python 3.11 || die "uv venv scyllasband"
    git clone --depth 1 https://github.com/lowkeytea/scyllasband venvs/scyllasband/src \
        || die "git clone scyllasband"
    # The package brings LiteRT (ai-edge-litert); every rig benches the LiteRT bundle.
    uv pip install --python venvs/scyllasband/bin/python -e venvs/scyllasband/src soundfile \
        || die "uv pip install scyllasband"
    (cd venvs/scyllasband/src && ../bin/python -m scyllasband download --flavor litert --yes) \
        || die "download scyllasband bundle"
    green "scyllasband: ok"
else
    echo "scyllasband: already installed"
fi

# --- Inflect v2 (Nano 3.96M + Micro 9.36M share this venv) ---
echo; cyan "=== Inflect v2 (Nano 3.96M + Micro 9.36M share this venv) ==="
if ! want inflect; then echo "inflect: skipped (not in install filter)"
elif [ ! -x venvs/inflect/bin/python ]; then
    uv venv venvs/inflect --python 3.11 || die "uv venv inflect"
    # Deps mirror the model repos' requirements.txt. phonemizer + espeakng-loader is
    # the same frontend stack KittenTTS uses. On Linux the PyPI torch wheel is already
    # CUDA-enabled (Ampere 3090 — no cu128 swap needed); on Mac the default torch is fine.
    uv pip install --python venvs/inflect/bin/python "torch>=2.6" "huggingface-hub>=0.36" \
        "numpy>=1.26,<3" "scipy>=1.13" "soundfile>=0.13" "phonemizer>=3.3" \
        "espeakng-loader>=0.2.4" "num2words>=0.5.14" "Unidecode>=1.3.8" psutil \
        || die "uv pip install inflect deps"
    # Not a PyPI package — each HF repo ships its own inference.py + runtime/.
    # Pinned to the 2.1.0 release SHAs (the project is young and still patching).
    # ~54 MB of weights total; evaluation/samples/docs/onnx are skipped.
    venvs/inflect/bin/python -c "from huggingface_hub import snapshot_download as d; [d(r, revision=v, local_dir=p, ignore_patterns=['evaluation/*','samples/*','assets/*','docs/*','onnx/*']) for r,v,p in [('owensong/Inflect-Nano-v2','e9993b04695c836ce221fb9614cc011523399f7e','venvs/inflect/src/Inflect-Nano-v2'),('owensong/Inflect-Micro-v2','132edf8700da8e0d3fa81cdc0fd8844926fc6582','venvs/inflect/src/Inflect-Micro-v2')]]" \
        || die "download inflect weights"
    green "inflect: ok"
else
    echo "inflect: already installed"
fi

# --- SteerTTS (23.1M + 17.6M flow refiner; steertts + steertts_noflow share this venv) ---
echo; cyan "=== SteerTTS (23.1M + 17.6M flow refiner) ==="
if ! want steertts; then echo "steertts: skipped (not in install filter)"
elif [ ! -x venvs/steertts/bin/python ]; then
    uv venv venvs/steertts --python 3.11 || die "uv venv steertts"
    uv pip install --python venvs/steertts/bin/python "huggingface-hub>=0.36" psutil \
        || die "uv pip install hf hub"
    # The HF repo IS the package (pyproject + steertts/ + weights). Pinned SHA; the
    # stale build/ and egg-info/ copies and the leaderboard Docker harness are skipped.
    venvs/steertts/bin/python -c "from huggingface_hub import snapshot_download as d; d('WhissleAI/steer-tts', revision='53b28c07778519df0103f35d188656c5cdc3232a', local_dir='venvs/steertts/src/steer-tts', ignore_patterns=['build/*','*.egg-info/*','leaderboard/*','samples/*'])" \
        || die "download steertts"
    # [all] adds transformers==5.19.0 (WavLM speaker encoder for cloning) + parselmouth.
    # On Linux the PyPI torch wheel is already CUDA-enabled — no cu128 swap needed.
    uv pip install --python venvs/steertts/bin/python "venvs/steertts/src/steer-tts[all]" \
        || die "uv pip install steertts"
    green "steertts: ok"
else
    echo "steertts: already installed"
fi

# --- AuroraTTS-100K (95.6K params, transformers remote code) ---
echo; cyan "=== AuroraTTS-100K ==="
if ! want auroratts; then echo "auroratts: skipped (not in install filter)"
elif [ ! -x venvs/auroratts/bin/python ]; then
    uv venv venvs/auroratts --python 3.11 || die "uv venv auroratts"
    # transformers pinned: the checkpoint ships trust_remote_code modeling code, and the
    # runner pins its revision. PyPI torch is CUDA-enabled on Linux.
    uv pip install --python venvs/auroratts/bin/python torch==2.8.0 "transformers==4.57.1" \
        safetensors huggingface-hub g2p_en nltk numpy soundfile psutil \
        || die "uv pip install auroratts"
    green "auroratts: ok"
else
    echo "auroratts: already installed"
fi

# --- Hojo-TTS-Light (40M preset + 80M cloner share this venv; ONNX Runtime, no torch) ---
echo; cyan "=== Hojo-TTS-Light ==="
if ! want hojo; then echo "hojo: skipped (not in install filter)"
elif [ ! -x venvs/hojo/bin/python ]; then
    uv venv venvs/hojo --python 3.12 || die "uv venv hojo"
    # Not a package: each size ships its own onnx_model.py; the runner imports from src.
    if [ ! -d venvs/hojo/src ]; then
        git clone https://github.com/HojoAI/Hojo-TTS-Light venvs/hojo/src || die "git clone hojo"
        git -C venvs/hojo/src checkout -q 7b2c674b0b02a979670a9496c9ed471ff99c05cf || die "pin hojo"
    fi
    # WeTextProcessing (pynini) left out: the runner skips TN on every rig so rigs match.
    # onnxruntime-gpu 1.21.1 per upstream (1.25 breaks the 80M decoder on CUDA); the
    # nvidia-* wheels give it CUDA 12 + cuDNN 9 (the runner's ort.preload_dlls loads them).
    # onnxruntime-gpu has no macOS wheel, so Darwin gets the CPU build at the same version.
    if [ "$(uname)" = "Darwin" ]; then
        HOJO_ORT=("onnxruntime==1.21.1")
    else
        HOJO_ORT=("onnxruntime-gpu==1.21.1"
            "nvidia-cudnn-cu12==9.*" "nvidia-cuda-runtime-cu12==12.*" "nvidia-cublas-cu12==12.*"
            "nvidia-cufft-cu12==11.*" "nvidia-curand-cu12==10.*" "nvidia-cuda-nvrtc-cu12==12.*")
    fi
    uv pip install --python venvs/hojo/bin/python "numpy>=1.26.4,<2" scipy librosa soundfile \
        tokenizers onnx huggingface_hub psutil "${HOJO_ORT[@]}" \
        || die "uv pip install hojo"
    venvs/hojo/bin/python -c "from huggingface_hub import snapshot_download as d; [d(r, revision=v, local_dir=p) for r,v,p in [('HojoAI/Hojo-TTS-Light-40M','c3cf21c77dc04b220aa4dabe20fc59e66a2a5485','venvs/hojo/models-40m'),('HojoAI/Hojo-TTS-Light','d9c02af95496b6363b44944326d71491ab8905b0','venvs/hojo/models-80m')]]" \
        || die "download hojo weights"
    green "hojo: ok"
else
    echo "hojo: already installed"
fi

# --- Phonon (Gradium ptts wheel, Rust runtime, no torch; phonon_31m + phonon_40m share this venv) ---
# phonon-40m-{en,fr,es} are gated: accept the terms on HF (auto-approved) before benching.
echo; cyan "=== Phonon (ptts wheel, Rust runtime) ==="
# The PyPI wheel is CPU-only (CUDA/Vulkan are from-source Cargo features). With nvcc and
# cargo on the box, build the same 0.7.1 sdist with --features cuda instead: its CPU path
# matches the wheel, so one venv serves the cpu and cuda cells (harness PTTS_CUDA).
# Checkpoints are pinned by revision in runners/phonon_runner.py and download on first load.
PTTS_PATH="/usr/local/cuda/bin:${CARGO_HOME:-$HOME/.cargo}/bin:$PATH"
if ! want ptts; then echo "ptts: skipped (not in install filter)"
else
    if [ ! -x venvs/ptts/bin/python ]; then
        uv venv venvs/ptts --python 3.11 || die "uv venv ptts"
        uv pip install --python venvs/ptts/bin/python "huggingface-hub>=0.36" numpy soundfile psutil \
            || die "uv pip install ptts deps"
    fi
    # Every "already installed" branch also requires the pinned version: a venv from an older pin
    # would otherwise be kept and bench the new checkpoints on the old runtime.
    PTTS_VER=0.7.1
    # Each check is ONE sys.exit on the whole condition: chaining two sys.exit calls made the
    # version check exit 0 before the cuda check ever ran.
    PTTS_IS_PIN="import ptts, sys; pin = ptts.__version__ == '$PTTS_VER'"
    PTTS_OK="$PTTS_IS_PIN; sys.exit(not pin)"
    if venvs/ptts/bin/python -c "$PTTS_IS_PIN; sys.exit(not (pin and 'cuda' in ptts.available_devices()))" 2>/dev/null; then
        echo "ptts: already installed (cuda build, $PTTS_VER)"
    elif PATH="$PTTS_PATH" command -v nvcc >/dev/null 2>&1 && PATH="$PTTS_PATH" command -v cargo >/dev/null 2>&1; then
        # ~1 min compile. --reinstall replaces a CPU wheel already in the venv.
        PATH="$PTTS_PATH" MATURIN_PEP517_ARGS="--features cuda" \
            uv pip install --python venvs/ptts/bin/python --reinstall-package ptts --no-binary ptts "ptts==$PTTS_VER" \
            || die "uv pip install ptts (cuda source build)"
        green "ptts: ok (cuda build)"
    elif venvs/ptts/bin/python -c "$PTTS_OK" 2>/dev/null; then
        echo "ptts: already installed (CPU wheel $PTTS_VER; no nvcc+cargo for a cuda build)"
    else
        yellow "ptts: no nvcc+cargo -> CPU-only PyPI wheel (no phonon cuda cell)"
        uv pip install --python venvs/ptts/bin/python "ptts==$PTTS_VER" || die "uv pip install ptts"
        green "ptts: ok"
    fi
fi

# --- LinnetTTS (VoxRT Rust runtime, no torch; CPU-only; weights pinned in runners/linnet_runner.py) ---
echo; cyan "=== LinnetTTS (Rust runtime) ==="
if ! want linnet; then echo "linnet: skipped (not in install filter)"
elif [ ! -x venvs/linnet/bin/python ]; then
    uv venv venvs/linnet --python 3.11 || die "uv venv linnet"
    uv pip install --python venvs/linnet/bin/python "linnet-tts==0.1.1" numpy soundfile psutil "huggingface-hub>=0.36" \
        || die "uv pip install linnet"
    green "linnet: ok"
else
    echo "linnet: already installed"
fi

# --- ribt (Rust + tang IR, no torch; CLI built with cargo, one binary per backend) ---
# Source + weights pinned (see runners/ribt_runner.py). Needs rustup and a C compiler (cc):
# the cpu backend compiles its kernels with cc at load. cuda build loads libcuda/libnvrtc
# dynamically and needs a CUDA 12 nvrtc (pip shim below); the cpu build needs only gcc.
echo; cyan "=== ribt (Rust CLI, cargo build) ==="
if ! want ribt; then echo "ribt: skipped (not in install filter)"
elif [ ! -x venvs/ribt/target-cpu/release/ribt-tts ]; then
    command -v cargo >/dev/null || [ -x "$HOME/.cargo/bin/cargo" ] || die "ribt: install Rust first (rustup)"
    export PATH="$HOME/.cargo/bin:$PATH"
    uv venv venvs/ribt --python 3.11 --allow-existing || die "uv venv ribt"
    uv pip install --python venvs/ribt/bin/python numpy soundfile scipy psutil "huggingface-hub>=0.36" || die "uv pip install ribt"
    [ -d venvs/ribt/src ] || git clone -q https://github.com/muni-works/ribt venvs/ribt/src || die "clone ribt"
    git -C venvs/ribt/src checkout -q e729c299bd095817577a47b4bb004361ac1d1843 || die "checkout ribt"
    (cd venvs/ribt/src && cargo build --release --no-default-features --features cpu --target-dir ../target-cpu) || die "cargo build ribt cpu"
    # CUDA backend + its nvrtc shim are Linux-only (no CUDA on macOS; the pip nvrtc has no mac wheel).
    if [ "$(uname -s)" = "Linux" ]; then
        (cd venvs/ribt/src && cargo build --release --no-default-features --features cuda --target-dir ../target-cuda) || echo "ribt: cuda build failed (cpu still usable)"
        # cudarc wants a CUDA 12 nvrtc (CUDA 13 dropped nvrtcGetNVVM); the runner puts this dir on LD_LIBRARY_PATH
        uv pip install --python venvs/ribt/bin/python "nvidia-cuda-nvrtc-cu12==12.8.*" || die "uv pip install ribt nvrtc12"
        mkdir -p venvs/ribt/nvrtc12 && ln -sf "$(readlink -f venvs/ribt/lib/python3*/site-packages/nvidia/cuda_nvrtc/lib/libnvrtc.so.12)" venvs/ribt/nvrtc12/libnvrtc.so
    fi
    venvs/ribt/bin/python -c "from huggingface_hub import snapshot_download as d; d('municipal-robotics/ribt', revision='901d7cf930f4d24261d0e5a97c1697158be59571', local_dir='venvs/ribt/weights')" || die "download ribt weights"
    green "ribt: ok"
else
    echo "ribt: already installed"
fi

# --- ZONOS3-Mini (Zyphra C++/ggml runtime, no torch; cpu + cuda zonos3-server builds) ---
# runners/zonos3_mini_runner.py drives zonos3-server. This is the ggml Q4 row; upstream's
# bf16 Python runtime (servers/sgl, Mini-SGLang) is a separate, not-yet-benched path.
echo; cyan "=== ZONOS3-Mini (ggml) ==="
# "Installed" = the completion marker written after EVERY step succeeded, AND a cuda build
# whenever nvcc is present (Linux) -- a failed download or a later toolkit re-runs this.
z3_done() {
    [ -f venvs/zonos3/.install-complete ] || return 1
    if [ "$(uname -s)" = "Linux" ] && command -v nvcc >/dev/null; then [ -x venvs/zonos3/bin-cuda/zonos3-server ] || return 1; fi
    return 0
}
if ! want zonos3_mini; then echo "zonos3_mini: skipped (not in install filter)"
elif ! z3_done; then
    rm -f venvs/zonos3/.install-complete
    command -v cmake >/dev/null || die "zonos3_mini: needs cmake + a C++17 compiler"
    uv venv venvs/zonos3 --python 3.12 --allow-existing || die "uv venv zonos3"
    uv pip install --python venvs/zonos3/bin/python numpy soundfile psutil "huggingface-hub>=0.36" || die "uv pip install zonos3"
    [ -d venvs/zonos3/src ] || git clone -q https://github.com/Zyphra/ZONOS3-Mini venvs/zonos3/src || die "clone zonos3"
    git -C venvs/zonos3/src checkout -q d5c266cfb96533445cc65041eda2f8a9b0d4d3b6 || die "checkout zonos3"
    git -C venvs/zonos3/src submodule update --init servers/ggml/ggml || die "zonos3 ggml submodule"
    # MSVC struct rename (harmless here) + ZONOS3_THREADS override for the backbone CPU backend
    # apply, or confirm already applied; otherwise fatal (a silent skip = 4-thread CPU backbone)
    if git -C venvs/zonos3/src apply --check --ignore-whitespace ../../../patches/zonos3_mini_ggml.patch 2>/dev/null; then
        git -C venvs/zonos3/src apply --ignore-whitespace ../../../patches/zonos3_mini_ggml.patch || die "patch zonos3"
    else
        git -C venvs/zonos3/src apply -R --check --ignore-whitespace ../../../patches/zonos3_mini_ggml.patch 2>/dev/null \
            || die "zonos3_mini: patches/zonos3_mini_ggml.patch neither applies nor is already applied"
    fi
    G=venvs/zonos3/src/servers/ggml
    # static ggml so the server can be copied out of the build tree
    cmake -S $G -B $G/build-cpu -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF && cmake --build $G/build-cpu -j --target zonos3-server || die "build zonos3 cpu"
    mkdir -p venvs/zonos3/bin-cpu && cp "$(find $G/build-cpu -name zonos3-server -type f | head -1)" venvs/zonos3/bin-cpu/
    if [ "$(uname -s)" = "Linux" ] && command -v nvcc >/dev/null; then
        cmake -S $G -B $G/build-cuda -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="86;120" \
            && cmake --build $G/build-cuda -j --target zonos3-server \
            && mkdir -p venvs/zonos3/bin-cuda && cp "$(find $G/build-cuda -name zonos3-server -type f | head -1)" venvs/zonos3/bin-cuda/ \
            || die "zonos3_mini: cuda build failed (nvcc present; fix the toolkit or remove it for a cpu-only install)"
    fi
    venvs/zonos3/bin/python -c "from huggingface_hub import snapshot_download as d; d('Zyphra/ZONOS3-Mini', revision='45deee5735477ed11a327e248294c466194c89e9', local_dir='venvs/zonos3/weights', allow_patterns=['gguf/zonos3-ptq.gguf','gguf/zac-keep2.gguf','gguf/spk-encoder.gguf','gguf/zac-encoder.gguf','gguf/ssl-teacher.gguf','gguf/voices/*'])" || die "download zonos3 weights"
    for f in venvs/zonos3/bin-cpu/zonos3-server venvs/zonos3/weights/gguf/zonos3-ptq.gguf venvs/zonos3/weights/gguf/zac-keep2.gguf; do
        [ -e "$f" ] || die "zonos3_mini: install incomplete, missing $f"
    done
    echo "d5c266c / weights 45deee5" > venvs/zonos3/.install-complete
    green "zonos3_mini: ok (cloning needs ffmpeg on PATH)"
else
    echo "zonos3_mini: already installed"
fi

# --- Underdog Woof (pure-numpy runtime, no torch; CPU-only; code + weights pinned in runners/woof_runner.py) ---
echo; cyan "=== Underdog Woof (numpy) ==="
if ! want woof; then echo "woof: skipped (not in install filter)"
elif [ ! -x venvs/woof/bin/python ]; then
    uv venv venvs/woof --python 3.11 || die "uv venv woof"
    uv pip install --python venvs/woof/bin/python numpy soundfile psutil "huggingface-hub>=0.36"         || die "uv pip install woof"
    green "woof: ok"
else
    echo "woof: already installed"
fi

# --- VoxMel 0.6B + 0.3B (torch; source pinned; weights + Vocos pinned in runners/voxmel_runner.py) ---
echo; cyan "=== VoxMel ==="
if ! want voxmel; then echo "voxmel: skipped (not in install filter)"
elif [ ! -x venvs/voxmel/bin/python ]; then
    uv venv venvs/voxmel --python 3.11 || die "uv venv voxmel"
    git clone https://github.com/VoxDance-Lab/VoxMel venvs/voxmel/src || die "git clone voxmel"
    git -C venvs/voxmel/src checkout 2588e79a28ca1722bb40c43815c7aae19ef9945b || die "checkout voxmel"
    uv pip install --python venvs/voxmel/bin/python -e venvs/voxmel/src soundfile psutil hf_xet \
        || die "uv pip install voxmel"
    uv pip install --python venvs/voxmel/bin/python torch==2.8.0 torchaudio==2.8.0 || die "torch voxmel"
    green "voxmel: ok"
else
    echo "voxmel: already installed"
fi

# --- tiny-voca (4.5M params, torch; source + dizione + weights pinned) ---
echo; cyan "=== tiny-voca ==="
if ! want tinyvoca; then echo "tinyvoca: skipped (not in install filter)"
elif [ ! -x venvs/tinyvoca/bin/python ]; then
    uv venv venvs/tinyvoca --python 3.11 || die "uv venv tinyvoca"
    git clone https://github.com/n4ze3m/tiny-voca venvs/tinyvoca/src/tiny-voca || die "git clone tinyvoca"
    git -C venvs/tinyvoca/src/tiny-voca checkout b8703fea86b88e0e6d3e225dfd244aea7b453e13 || die "checkout tinyvoca"
    # dizione = the author's phonemizer; the checkpoint fingerprints it, so pin the commit.
    uv pip install --python venvs/tinyvoca/bin/python torch==2.8.0 -e venvs/tinyvoca/src/tiny-voca         "dizione @ git+https://github.com/n4ze3m/dizione@f8629fe989f3d0db5f440f9b3c6f0154f2e6110f"         huggingface-hub soundfile psutil || die "uv pip install tinyvoca"
    venvs/tinyvoca/bin/python -c "from huggingface_hub import snapshot_download as d; d('n4ze3m/tiny-voca', revision='5131e959f6da837cb855b02694341efbdba6fdf0', local_dir='venvs/tinyvoca/src/weights', ignore_patterns=['samples/*','onnx/*'])"         || die "download tinyvoca weights"
    green "tinyvoca: ok"
else
    echo "tinyvoca: already installed"
fi

# --- Vaniq-Edge (8.5M VITS, one fixed voice) ---
echo; cyan "=== Vaniq-Edge (8.5M VITS, one fixed voice) ==="
if ! want vaniq; then echo "vaniq: skipped (not in install filter)"
elif [ ! -x venvs/vaniq/bin/python ]; then
    uv venv venvs/vaniq --python 3.11 || die "uv venv vaniq"
    # Deps mirror the repo's requirements.txt. Same phonemizer + espeakng-loader
    # frontend as inflect/kittentts. On Linux the PyPI torch wheel is already
    # CUDA-enabled (Ampere 3090 — no cu128 swap); on Mac the default torch is fine.
    uv pip install --python venvs/vaniq/bin/python "torch>=2.6" "huggingface-hub>=0.36" \
        "numpy>=1.26,<3" "scipy>=1.13" "soundfile>=0.13" "phonemizer>=3.3" \
        "espeakng-loader>=0.2.4" "num2words>=0.5.14" "Unidecode>=1.3.8" psutil \
        || die "uv pip install vaniq deps"
    # Not a PyPI package — the HF repo ships inference.py plus a vendored copy of the
    # original jaywalnut310/vits tree under vits_core/. Pinned to the v1.0.1 SHA (young
    # repo, still patching). ~36 MB of weights; assets/samples/onnx/filelists skipped.
    # monotonic_align/build is skipped deliberately: it holds a prebuilt Cython .so for
    # linux-x86_64 + cp312 ONLY, so it is unimportable even here on the 3.11 venv. It is
    # training-only code (models.py uses maximum_path in the training forward, never in
    # infer()), so the runner stubs the module out instead of building it.
    venvs/vaniq/bin/python -c "from huggingface_hub import snapshot_download as d; d('Abiray/Vaniq-Edge', revision='b44ba2107983b7bc0704ffe52f4a3c3ef2a7ca86', local_dir='venvs/vaniq/src/Vaniq-Edge', ignore_patterns=['assets/*','samples/*','onnx/*','vits_core/filelists/*','vits_core/resources/*','vits_core/monotonic_align/build/*','vits_core/*.ipynb'])" \
        || die "download vaniq weights"
    green "vaniq: ok"
else
    echo "vaniq: already installed"
fi

# --- SupraTTS-0.1-Beta (Glow-TTS + HiFi-GAN, one fixed voice) ---
echo; cyan "=== SupraTTS-0.1-Beta (Glow-TTS + HiFi-GAN, one fixed voice) ==="
if ! want supratts; then echo "supratts: skipped (not in install filter)"
elif [ ! -x venvs/supratts/bin/python ]; then
    # Coqui's espeak phonemizer shells out to the espeak-ng EXECUTABLE (not the lib).
    command -v espeak-ng >/dev/null || die "supratts needs espeak-ng: apt install espeak-ng / brew install espeak-ng"
    uv venv venvs/supratts --python 3.11 || die "uv venv supratts"
    # Same pins as the coqui stanza: transformers<5 (XTTS import needs
    # isin_mps_friendly), torch<2.9 (avoid the torchcodec/FFmpeg IO path). PyPI torch
    # is already CUDA-enabled on Linux.
    uv pip install --python venvs/supratts/bin/python coqui-tts soundfile numpy \
        "transformers>=4.45,<5.0" "torch<2.9" "torchaudio<2.9" \
        || die "uv pip install supratts deps"
    # Not a PyPI package — HF repo ships infer_v2.py + full training checkpoints.
    venvs/supratts/bin/python -c "from huggingface_hub import snapshot_download as d; d('SupraLabs/SupraTTS-0.1-Beta', revision='49d39b7b53f75c47199fb5f1b7650b0ae7e5d874', local_dir='venvs/supratts/src/SupraTTS-0.1-Beta', ignore_patterns=['*.wav'])" \
        || die "download supratts weights"
    green "supratts: ok"
else
    echo "supratts: already installed"
fi

# --- Audio8 TTS Preview (0.6B base eager + ScrappyLabs compiled fastpath + 0.1B share this venv) ---
echo; cyan "=== Audio8 TTS Preview (0.6B base eager + compiled fastpath + 0.1B share this venv) ==="
if ! want audio8; then echo "audio8: skipped (not in install filter)"
else
if [ ! -x venvs/audio8/bin/python ]; then
    uv venv venvs/audio8 --python 3.11 || die "uv venv audio8"
    # transformers is PINNED, not floored: the checkpoint ships its modeling code via
    # trust_remote_code written against the 4.57.x generate/cache API, and a free
    # resolve picks transformers 5.x, which loads the weights but breaks the custom
    # arktts generate path far from the error site. Upstream flags this too.
    # On Linux the PyPI torch wheel is already CUDA-enabled (Ampere 3090 — no cu128
    # swap needed); PyPI `triton` is the real Linux wheel, so no triton-windows here.
    uv pip install --python venvs/audio8/bin/python "torch>=2.5" "torchaudio>=2.5" \
        "transformers==4.57.5" "tokenizers>=0.20" "soundfile>=0.12" "safetensors>=0.4" \
        "numpy<3" huggingface_hub psutil \
        || die "uv pip install audio8 deps"
    green "audio8: venv ok"
else
    echo "audio8: venv already installed"
fi
# Per-CHECKPOINT guards, deliberately outside the venv check. The venv-existence
# guard alone means a rig that installed audio8 before a checkpoint was added would
# silently never download it, and the missing-dir error only surfaces at bench time.
# 0.6B base weights (~1.1 GB); the fastpath repo is inference CODE ONLY
# (fast_arktts.py + example/benchmark) — no weights of its own, so the runner points
# it at the 0.6B checkpoint and both rows are the same weights, different engine.
if [ ! -d venvs/audio8/src/Audio8-TTS-Preview-0.6b ]; then
    venvs/audio8/bin/python -c "from huggingface_hub import snapshot_download as d; d('Audio8/Audio8-TTS-Preview-0.6b', local_dir='venvs/audio8/src/Audio8-TTS-Preview-0.6b', ignore_patterns=['*.jpeg','*.png','samples/*'])" \
        || die "download audio8 0.6B weights"
fi
if [ ! -d venvs/audio8/src/fastpath ]; then
    venvs/audio8/bin/python -c "from huggingface_hub import snapshot_download as d; d('scrappylabsai/audio8-tts-fastpath', local_dir='venvs/audio8/src/fastpath')" \
        || die "download audio8 fastpath code"
fi
# 0.1B (~1.7 GB): a DIFFERENT, smaller checkpoint — Falcon-H1 hybrid slow AR
# (attention + Mamba) where the 0.6B's is plain attention. Falcon-H1 itself ships in the
# pinned transformers 4.57.5, so the checkpoint loads with no extra install. It does NOT
# run at full speed: without mamba-ssm + causal-conv1d (neither has a Windows wheel)
# transformers falls back to a naive Python loop over Mamba timesteps. Correct output,
# ~0.35x RTFx on a 5090. Install those two on Linux to get the real number.
if [ ! -d venvs/audio8/src/Audio8-TTS-Preview-0.1b ]; then
    venvs/audio8/bin/python -c "from huggingface_hub import snapshot_download as d; d('Audio8/Audio8-TTS-Preview-0.1b', local_dir='venvs/audio8/src/Audio8-TTS-Preview-0.1b', ignore_patterns=['*.jpeg','*.png','samples/*'])" \
        || die "download audio8 0.1B weights"
fi
# Realistic 0.6B: weights-only fine-tune of the Preview 0.6B (same code + codec).
# Pinned to the benched revision: it loads with trust_remote_code, so an unpinned
# download would execute whatever modeling code the repo holds at install time.
if [ ! -d venvs/audio8/src/Audio8-TTS-Realistic-0.6b ]; then
    venvs/audio8/bin/python -c "from huggingface_hub import snapshot_download as d; d('Edge0/Audio8-TTS-Realistic-0.6b', revision='1e857568bfd4f02931aca3988ee773a44d2d26d3', local_dir='venvs/audio8/src/Audio8-TTS-Realistic-0.6b', ignore_patterns=['*.jpeg','*.png','assets/*'])" \
        || die "download audio8 Realistic 0.6B weights"
fi
# Mamba fast-path kernels for the 0.1B's Falcon-H1 hybrid AR. Linux-only: both build
# CUDA kernels from source and neither ships a Windows wheel, which is why the Windows
# row is a floor. Without them transformers logs "The fast path is not available ...
# Falling back to the naive implementation" and runs a Python loop over Mamba timesteps
# -- correct output, roughly half speed. MEASURED on the 3090 (warm cuda, mean over the
# 5 canonical prompts): 0.44x RTFx naive -> 0.87x with the kernels. The source build is
# ~11 min; MAX_JOBS caps the nvcc fan-out so it does not exhaust RAM.
if ! venvs/audio8/bin/python -c "import mamba_ssm, causal_conv1d" 2>/dev/null; then
    uv pip install --python venvs/audio8/bin/python setuptools wheel packaging ninja \
        || die "uv pip install audio8 mamba build deps"
    MAX_JOBS=${MAX_JOBS:-8} uv pip install --python venvs/audio8/bin/python \
        --no-build-isolation causal-conv1d mamba-ssm \
        || die "uv pip install mamba-ssm/causal-conv1d (audio8 0.1B fast path)"
    green "audio8: mamba fast-path kernels built"
else
    echo "audio8: mamba fast-path kernels already present"
fi
green "audio8: ok (0.6B base + fastpath + 0.1B + Realistic 0.6B via --variant; first fastpath run compiles ~370s, then inductor-cached)"
fi

# --- ChatterBox-TTS (base 1.2B + Turbo ~744M share this venv) ---
echo; cyan "=== ChatterBox-TTS (base 1.2B + Turbo ~744M share this venv) ==="
if ! want chatterbox; then echo "chatterbox: skipped (not in install filter)"
elif [ ! -x venvs/chatterbox/bin/python ]; then
    uv venv venvs/chatterbox --python 3.11 || die "uv venv chatterbox"
    uv pip install --python venvs/chatterbox/bin/python chatterbox-tts soundfile numpy \
        || die "uv pip install chatterbox-tts"
    # perth (ChatterBox watermarker) imports pkg_resources (removed in setuptools 80+)
    uv pip install --python venvs/chatterbox/bin/python "setuptools<80" \
        || die "uv pip install setuptools"
    # Chatterbox Turbo (~744M GPT2-based AR model, Dec 2025). Same venv, same runner
    # dispatched via --variant turbo. Weights auto-download from ResembleAI/chatterbox-turbo
    # on first use; the turbo checkpoint uses the base tokenizer from ResembleAI/chatterbox.
    # On CUDA Linux systems, swap in cu128 wheels for Blackwell; on Mac the default torch is fine.
    # uv pip install --python venvs/chatterbox/bin/python --reinstall torch torchaudio --index-url https://download.pytorch.org/whl/cu128
    green "chatterbox: ok (base 1.2B GPU-targeted + Turbo ~744M AR; both via --variant)"
else
    echo "chatterbox: already installed"
fi

# --- F5-TTS ---
echo; cyan "=== F5-TTS ==="
if ! want f5tts; then echo "f5tts: skipped (not in install filter)"
elif [ ! -x venvs/f5tts/bin/python ]; then
    uv venv venvs/f5tts --python 3.11 || die "uv venv f5tts"
    uv pip install --python venvs/f5tts/bin/python f5-tts soundfile numpy \
        || die "uv pip install f5-tts"
    # Pin datasets<3.0 to avoid pulling torchcodec into the import chain.
    # Mac/Linux generally have FFmpeg DLLs available, but consistency helps.
    uv pip install --python venvs/f5tts/bin/python "datasets<3.0" \
        || die "uv pip install datasets"
    # f5-tts pins hydra-core 1.0.7 + omegaconf 2.0.6 which trip on Python 3.11's
    # stricter dataclass rules (mutable default ValueError). Bump to versions
    # that accept frozen field types.
    uv pip install --python venvs/f5tts/bin/python --upgrade "hydra-core>=1.3" "omegaconf>=2.3" \
        || die "uv pip install hydra-core/omegaconf upgrade"
    green "f5tts: ok (GPU-targeted — expect <0.1x RTF on CPU)"
else
    echo "f5tts: already installed"
fi

# --- WavTTS 0.67B (cwx-worst-one/worstchan, MIT code / CC-BY-NC-4.0 weights, raw-waveform DiT, 16kHz, zero-shot cloning) ---
echo; cyan "=== WavTTS 0.67B (raw-waveform DiT, 16kHz, zero-shot cloning) ==="
if ! want wavtts; then echo "wavtts: skipped (not in install filter)"
elif [ ! -x venvs/wavtts/bin/python ]; then
    uv venv venvs/wavtts --python 3.11 || die "uv venv wavtts"
    [ -d venvs/wavtts/src ] || git clone https://github.com/cwx-worst-one/WavTTS venvs/wavtts/src || die "git clone WavTTS"
    # WavTTS is F5-based, CUDA-only. On Linux the PyPI torch the editable install pulls is
    # already CUDA-enabled (Ampere 3090 — no cu128 swap needed). torchcodec is a hard dep but
    # stays dormant: the runner monkey-patches torchaudio.load to soundfile (the f5tts dodge).
    # numpy<2.0 + pydantic<=2.10.6 are pinned by the package.
    uv pip install --python venvs/wavtts/bin/python -e venvs/wavtts/src \
        || die "uv pip install wavtts"
    green "wavtts: ok (16kHz raw-waveform DiT; checkpoint auto-downloads from HF on first run)"
else
    echo "wavtts: already installed"
fi

# --- Coqui XTTS-v2 (idiap fork) ---
echo; cyan "=== Coqui XTTS-v2 (idiap fork) ==="
if ! want coqui; then echo "coqui: skipped (not in install filter)"
elif [ ! -x venvs/coqui/bin/python ]; then
    uv venv venvs/coqui --python 3.11 || die "uv venv coqui"
    # Original coqui-ai/TTS is archived; idiap/coqui-ai-TTS is the maintained
    # fork. PyPI package is `coqui-tts` (the old `TTS` name is squatted).
    uv pip install --python venvs/coqui/bin/python coqui-tts soundfile numpy \
        || die "uv pip install coqui-tts"
    # Pin transformers<5.0 because XTTS imports `isin_mps_friendly` from
    # transformers.pytorch_utils which was removed in transformers 5.x.
    uv pip install --python venvs/coqui/bin/python "transformers>=4.45,<5.0" \
        || die "uv pip install transformers"
    # Pin torch<2.9 because Coqui requires torchcodec for audio IO starting
    # with torch 2.9 / torchaudio 2.9. torch 2.8 still uses the soundfile
    # backend directly so this avoids the torchcodec FFmpeg-DLL pain on Win.
    # For CUDA later: uv pip install --python venvs/coqui/bin/python --reinstall "torch<2.9" "torchaudio<2.9" --index-url https://download.pytorch.org/whl/cu128
    uv pip install --python venvs/coqui/bin/python "torch<2.9" "torchaudio<2.9" \
        || die "uv pip install torch"
    green "coqui: ok (XTTS-v2 ~2GB downloads on first use; non-commercial CPML license)"
else
    echo "coqui: already installed"
fi

# --- VibeVoice-Realtime-0.5B (community fork) ---
echo; cyan "=== VibeVoice-Realtime-0.5B (community fork) ==="
if ! want vibevoice; then echo "vibevoice: skipped (not in install filter)"
elif [ ! -x venvs/vibevoice/bin/python ]; then
    uv venv venvs/vibevoice --python 3.11 || die "uv venv vibevoice"
    # The official microsoft/VibeVoice repo was taken down then partially restored
    # WITHOUT code. The community fork keeps the original code and added a
    # working streaming variant in 2025-12-04. The pypi `vibevoice==0.0.1` ships
    # the base architecture only (no streaming class), so install from the fork.
    uv pip install --python venvs/vibevoice/bin/python \
        "git+https://github.com/vibevoice-community/VibeVoice" torch soundfile numpy \
        || die "uv pip install vibevoice (community fork)"
    # bitsandbytes for the 7B Q8 weights (Linux Q8 path); harmless on Windows.
    # Must be a recent build (>=0.49.2): older 0.48.x breaks its CUDA detection
    # ("requires the latest version of bitsandbytes") once librosa/scipy land in
    # this venv via the global NAQ-deps step below. -U pins it forward.
    uv pip install --python venvs/vibevoice/bin/python -U "bitsandbytes>=0.49.2" \
        || die "uv pip install bitsandbytes for vibevoice 7b Q8"
    green "vibevoice: ok (voice .pt presets auto-download on first use to ~/.cache/vibevoice-voices)"
else
    echo "vibevoice: already installed"
fi

# --- OmniVoice (k2-fsa, 600+ languages) ---
echo; cyan "=== OmniVoice (k2-fsa, 600+ languages) ==="
if ! want omnivoice; then echo "omnivoice: skipped (not in install filter)"
elif [ ! -x venvs/omnivoice/bin/python ]; then
    uv venv venvs/omnivoice --python 3.11 || die "uv venv omnivoice"
    uv pip install --python venvs/omnivoice/bin/python omnivoice soundfile numpy \
        || die "uv pip install omnivoice"
    # CPU wheels by default on Mac/Linux. CUDA users can swap to cu128 manually:
    # uv pip install --python venvs/omnivoice/bin/python --reinstall torch torchaudio --index-url https://download.pytorch.org/whl/cu128
    green "omnivoice: ok (zero-shot cloning, 600+ langs, weights auto-download from HF on first use)"
else
    echo "omnivoice: already installed"
fi

# --- Reverb-TTS (Software Mansion, 297M distilled OmniVoice, presets + cloning) ---
echo; cyan "=== Reverb-TTS (Software Mansion, 297M distilled OmniVoice) ==="
if ! want reverb; then echo "reverb: skipped (not in install filter)"
elif ! { [ -x venvs/reverb/bin/python ] && venvs/reverb/bin/python -c "import reverb_tts, soundfile" 2>/dev/null; }; then
    # Gate on the import, not the interpreter: a failed install leaves a bare venv
    # that would otherwise read as "already installed" on retry.
    [ -x venvs/reverb/bin/python ] || uv venv venvs/reverb --python 3.11 || die "uv venv reverb"
    # PyPI torch on Linux is already CUDA-enabled.
    uv pip install --python venvs/reverb/bin/python "reverb-tts==1.0.0" soundfile numpy || die "uv pip install reverb-tts"
    green "reverb: ok (16 presets + cloning, weights auto-download from HF on first use)"
else
    echo "reverb: already installed"
fi

# --- TontaubeV1.1-int4 (craitech, Tontaube Community License 1.0) — LINUX-ONLY ---
# Upstream supports Linux only (no native Windows/macOS). Source clone of the inference
# server at tag v1.1.0 (commit ef254ca) + `uv sync --frozen` from its own uv.lock into
# venvs/tontaube (Python 3.12, torch 2.9.1 cu128, vllm 0.16.0 pulled by the lock even
# though the runner uses the "lite" backend). Weights (TontaubeAI/TontaubeV1.1-int4,
# revision v1.1.0 = sha 2cff8331) + DualCodec/W2V-BERT/VibeVoice/MossFormer2 download on
# first load. The CPU path JIT-builds C++ kernels on first load (needs g++; ninja comes
# from the venv). runners/tontaube_runner.py calls the server's /predict coroutine in-process.
echo; cyan "=== TontaubeV1.1-int4 (craitech, Linux-only, lite backend) ==="
if ! want tontaube; then echo "tontaube: skipped (not in install filter)"
elif [ "$(uname -s)" != "Linux" ]; then
    # The frozen lock pulls vllm/flashinfer/nvidia-* wheels with no macOS artifacts.
    echo "tontaube: skipped (Linux-only; upstream does not support $(uname -s))"
elif ! { command -v ffmpeg >/dev/null && command -v ffprobe >/dev/null; }; then
    # FFmpeg is an upstream system requirement (its README: "FFmpeg, and the Opus
    # runtime"; pydub decodes base64 references through it). Skip loudly without it.
    red "tontaube: needs ffmpeg + ffprobe on PATH (e.g. sudo apt install ffmpeg) — skipped"
elif ! { [ -x venvs/tontaube/bin/python ] && venvs/tontaube/bin/python -c "import sys; sys.path.insert(0, 'venvs/tontaube/src'); import app.main, soundfile" 2>/dev/null; }; then
    if [ ! -d venvs/tontaube/src ]; then
        git clone --branch v1.1.0 --depth 1 https://github.com/craitech/tontaube.git venvs/tontaube/src \
            || die "git clone tontaube"
    fi
    # --allow-existing: the source clone above already made venvs/tontaube non-empty.
    [ -x venvs/tontaube/bin/python ] || uv venv venvs/tontaube --python 3.12 --allow-existing || die "uv venv tontaube"
    ( cd venvs/tontaube/src && UV_PROJECT_ENVIRONMENT="$(cd ../ && pwd)" uv sync --frozen ) \
        || die "uv sync tontaube"
    green "tontaube: ok (46 bundled voices + cloning; weights auto-download from HF on first use)"
else
    echo "tontaube: already installed"
fi

# --- ZipVoice (k2-fsa, 123M, flow matching, zero-shot cloning) ---
echo; cyan "=== ZipVoice (k2-fsa, 123M, flow matching, zero-shot cloning) ==="
if ! want zipvoice; then echo "zipvoice: skipped (not in install filter)"
elif [ ! -x venvs/zipvoice/bin/python ]; then
    # No pip wheel — source clone + editable install. Same lab as OmniVoice.
    # pyproject.toml in the repo has no [build-system]; we patch it before installing.
    uv venv venvs/zipvoice --python 3.11 || die "uv venv zipvoice"
    if [ ! -d venvs/zipvoice/src ]; then
        git clone --depth 1 https://github.com/k2-fsa/ZipVoice venvs/zipvoice/src \
            || die "git clone zipvoice"
    fi
    # Patch pyproject.toml so editable install works (upstream has no [build-system]).
    if ! grep -q '\[build-system\]' venvs/zipvoice/src/pyproject.toml 2>/dev/null; then
        printf '[build-system]\nbuild-backend = "setuptools.build_meta"\nrequires = ["setuptools>=61"]\n\n[project]\nname = "zipvoice"\nversion = "0.1.0"\n\n[tool.setuptools.packages.find]\ninclude = ["zipvoice*"]\n\n' \
            | cat - venvs/zipvoice/src/pyproject.toml > /tmp/pj_tmp && mv /tmp/pj_tmp venvs/zipvoice/src/pyproject.toml
    fi
    uv pip install --python venvs/zipvoice/bin/python -e venvs/zipvoice/src \
        || die "uv pip install zipvoice editable"
    uv pip install --python venvs/zipvoice/bin/python -r venvs/zipvoice/src/requirements.txt \
        || die "uv pip install zipvoice requirements"
    # k2 is NOT required for inference — skip it.
    # requirements.txt pulls torch 2.11+, whose torchaudio routes audio loading through
    # torchcodec — install it so reference wavs load. torchcodec needs FFmpeg shared libs
    # (FFmpeg 4-8); zipvoice_runner.py adds the ffmpeg lib dir to LD_LIBRARY_PATH at runtime
    # so a non-standard FFmpeg (e.g. linuxbrew) is found. Windows needs the "full-shared"
    # FFmpeg build (ships DLLs). To skip torchcodec entirely, pin torch<2.9 instead, e.g.:
    #   uv pip install --python venvs/zipvoice/bin/python "torch==2.8.0+cu128" "torchaudio==2.8.0+cu128" --index-url https://download.pytorch.org/whl/cu128
    uv pip install --python venvs/zipvoice/bin/python torchcodec \
        || yellow "zipvoice: torchcodec install failed — reference loading will fail (pin torch<2.9 to avoid it)"
    green "zipvoice: ok (zero-shot cloning zh+en, 123M, weights auto-download from HF on first use)"
else
    echo "zipvoice: already installed"
fi

# --- VoxCPM-0.5B (OpenBMB, multilingual cloning) ---
echo; cyan "=== VoxCPM-0.5B (OpenBMB, multilingual cloning) ==="
if ! want voxcpm; then echo "voxcpm: skipped (not in install filter)"
elif [ ! -x venvs/voxcpm/bin/python ]; then
    # voxcpm requires Python >=3.10 <3.13 and torch >=2.5.
    uv venv venvs/voxcpm --python 3.11 || die "uv venv voxcpm"
    uv pip install --python venvs/voxcpm/bin/python voxcpm soundfile numpy \
        || die "uv pip install voxcpm"
    green "voxcpm: ok (zero-shot cloning, 0.5B variant; runner uses openbmb/VoxCPM-0.5B)"
else
    echo "voxcpm: already installed"
fi

# --- Magpie-TTS Multilingual 357M (NVIDIA NeMo, predefined voices, 9 langs) ---
echo; cyan "=== Magpie-TTS Multilingual 357M (NVIDIA NeMo, predefined voices, 9 langs) ==="
if ! want magpie; then echo "magpie: skipped (not in install filter)"
elif [ ! -x venvs/magpie/bin/python ]; then
    uv venv venvs/magpie --python 3.11 || die "uv venv magpie"
    # nemo_toolkit[tts] pulls nemo_text_processing -> pynini. On Mac/Linux pynini
    # has wheels and the [tts] extra works fine. We mirror the Windows recipe
    # below (skip [tts], install deps individually) for cross-platform parity
    # and so the runner's do_tts(apply_TN=False) call path is consistent.
    uv pip install --python venvs/magpie/bin/python nemo_toolkit \
        || die "uv pip install nemo_toolkit"
    # Pin hydra-core>=1.3 + omegaconf>=2.3 — nemo_toolkit's default resolver picks
    # hydra-core 1.0.7 / omegaconf 2.0.6 which trip Python 3.11's stricter dataclass
    # rules ("mutable default ... Override"). Same fix as f5tts/indextts.
    uv pip install --python venvs/magpie/bin/python "hydra-core>=1.3" "omegaconf>=2.3" "lightning>2.2.1,<=2.4.0" "pytorch-lightning>2.2.1,<=2.4.0" fiddle cloudpickle wrapt "ruamel.yaml" wget braceexpand webdataset huggingface_hub editdistance "jiwer>=3.1.0,<4.0.0" "peft<=0.18.0" wandb sacremoses "sentencepiece<1.0.0" "datasets>=3.2.0" inflect \
        || die "uv pip install nemo core deps"
    uv pip install --python venvs/magpie/bin/python attrdict "cdifflib==1.2.6" einops kornia librosa matplotlib nltk pandas seaborn \
        || die "uv pip install nemo TTS safe deps"
    uv pip install --python venvs/magpie/bin/python nv_one_logger_core nv_one_logger_training_telemetry nv_one_logger_pytorch_lightning_integration \
        || die "uv pip install nemo telemetry"
    uv pip install --python venvs/magpie/bin/python lhotse pyannote.core pyannote.metrics kaldi-python-io marshmallow optuna pydub pyloudnorm resampy sacrebleu whisper_normalizer ipython \
        || die "uv pip install nemo ASR-eager deps"
    # Per-language G2P tokenizers - Magpie's multilingual config instantiates ALL
    # of these at load time even if you only generate English.
    uv pip install --python venvs/magpie/bin/python jieba pypinyin pypinyin-dict janome pyopenjtalk \
        || die "uv pip install nemo per-lang G2P"
    uv pip install --python venvs/magpie/bin/python kaldialign soundfile numpy \
        || die "uv pip install magpie-specific deps"
    green "magpie: ok (predefined voices, gated on HF - run 'uvx hf auth login' if not done; apply_TN forced False)"
else
    echo "magpie: already installed"
fi

# --- Qwen3-TTS-Base 1.7B (Alibaba Qwen, zero-shot cloning, 10 langs) ---
echo; cyan "=== Qwen3-TTS-Base 1.7B (Alibaba Qwen, zero-shot cloning, 10 langs) ==="
if ! want qwentts; then echo "qwentts: skipped (not in install filter)"
elif [ ! -x venvs/qwentts/bin/python ]; then
    # qwen-tts targets Python 3.12 upstream.
    uv venv venvs/qwentts --python 3.12 || die "uv venv qwentts"
    uv pip install --python venvs/qwentts/bin/python qwen-tts soundfile numpy \
        || die "uv pip install qwen-tts"
    # FlashAttention 2 is recommended for best perf on Linux; on Mac the runner
    # falls back to default SDPA. We skip the flash-attn install here so the
    # script works on both - users on Linux with CUDA can `pip install flash-attn`
    # after for the perf bump.
    green "qwentts: ok (covers 1.7B Base + both 0.6B checkpoints)"
else
    echo "qwentts: already installed"
fi

# --- faster-qwen3-tts (CUDA-graph fast path for Qwen3-TTS-Base 1.7B) ---
echo; cyan "=== faster-qwen3-tts (CUDA-graph fast path for Qwen3-TTS-Base 1.7B) ==="
if ! want qwentts_fast; then echo "qwentts_fast: skipped (not in install filter)"
elif [ ! -x venvs/qwentts_fast/bin/python ]; then
    uv venv venvs/qwentts_fast --python 3.11 || die "uv venv qwentts_fast"
    # CUDA-only on Linux/Windows; on Mac this installs CPU torch but the runner
    # will report CUDA unavailable and the bench cell will fail gracefully.
    uv pip install --python venvs/qwentts_fast/bin/python \
        --index-url https://download.pytorch.org/whl/cu128 \
        torch torchaudio \
        || die "torch cu128 in qwentts_fast"
    uv pip install --python venvs/qwentts_fast/bin/python \
        faster-qwen3-tts soundfile numpy \
        || die "faster-qwen3-tts install"
    green "qwentts_fast: ok (CUDA-graph fast path, same Qwen3-TTS-Base 1.7B weights; CUDA-only)"
else
    echo "qwentts_fast: already installed"
fi

# --- IndexTTS-2 (Bilibili Index, zero-shot cloning + emotion control) ---
echo; cyan "=== IndexTTS-2 (Bilibili Index, zero-shot cloning + emotion control) ==="
if ! want indextts; then echo "indextts: skipped (not in install filter)"
elif [ ! -x venvs/indextts/bin/python ]; then
    # Source clone (no pip wheel). Model weights (IndexTeam/IndexTTS-2) are
    # downloaded by huggingface_hub on first runner call (~5GB), not here.
    uv venv venvs/indextts --python 3.11 || die "uv venv indextts"
    if [ ! -d venvs/indextts/src ]; then
        # Pinned: upstream HEAD is the 2.5-era tree; the IndexTTS-2 row was measured on 830f6f8.
        git clone https://github.com/index-tts/index-tts venvs/indextts/src \
            || die "git clone index-tts"
        git -C venvs/indextts/src checkout -q 830f6f8 || die "pin index-tts 830f6f8"
    fi
    uv pip install --python venvs/indextts/bin/python -e venvs/indextts/src soundfile numpy huggingface_hub \
        || die "uv pip install indextts source"
    # IndexTTS-2 transitively pins omegaconf 2.0.6 (returns None for missing
    # keys instead of raising AttributeError, breaking RepCodec init) and a
    # protobuf >= 4 wheel that conflicts with its own legacy _pb2 stubs.
    uv pip install --python venvs/indextts/bin/python --upgrade "omegaconf>=2.3" "protobuf<3.21" \
        || die "uv pip install indextts omegaconf/protobuf pins"
    green "indextts: ok (zero-shot cloning, wav only, weights auto-download from HF on first use)"
else
    echo "indextts: already installed"
fi

# --- IndexTTS-2.5 (Bilibili Index, zero-shot cloning, zh/en/ja/es/ar) ---
echo; cyan "=== IndexTTS-2.5 (Bilibili Index, zero-shot cloning, zh/en/ja/es/ar) ==="
if ! want indextts25; then echo "indextts25: skipped (not in install filter)"
elif [ ! -x venvs/indextts25/bin/python ]; then
    # Separate venv from indextts (upstream 2.5 pins numpy 2.2 / torch 2.8).
    # PyPI torch is CUDA-enabled on Linux. Weights auto-download on first call.
    uv venv venvs/indextts25 --python 3.11 || die "uv venv indextts25"
    if [ ! -d venvs/indextts25/src ]; then
        git clone https://github.com/index-tts/index-tts venvs/indextts25/src \
            || die "git clone index-tts (2.5)"
        git -C venvs/indextts25/src checkout -q d9e41aa || die "pin index-tts d9e41aa"
    fi
    uv pip install --python venvs/indextts25/bin/python -e venvs/indextts25/src soundfile huggingface_hub \
        || die "uv pip install indextts25 source"
    green "indextts25: ok (zero-shot cloning, wav only, weights auto-download from HF on first use)"
else
    echo "indextts25: already installed"
fi

# --- Ming-3.0-tts 0.5B (inclusionAI, preset voices + cloning, 7 langs) ---
echo; cyan "=== Ming-3.0-tts 0.5B (inclusionAI, preset voices + cloning, 7 langs) ==="
if ! want ming; then echo "ming: skipped (not in install filter)"
elif [ ! -x venvs/ming/bin/python ]; then
    # Plain repo clone (no package); the runner puts src on sys.path and disables
    # text normalization (pynini) so both rigs run identical inputs. torch 2.8 to
    # match the Windows rig (PyPI torch is CUDA-enabled on Linux).
    uv venv venvs/ming --python 3.11 || die "uv venv ming"
    if [ ! -d venvs/ming/src ]; then
        git clone https://github.com/inclusionAI/Ming-3.0-tts venvs/ming/src || die "git clone Ming-3.0-tts"
        git -C venvs/ming/src checkout -q e999c39 || die "pin Ming-3.0-tts e999c39"
    fi
    uv pip install --python venvs/ming/bin/python -r venvs/ming/src/requirements.txt \
        || die "uv pip install ming requirements"
    uv pip install --python venvs/ming/bin/python "torch==2.8.*" "torchaudio==2.8.*" \
        || die "torch 2.8 for ming"
    green "ming: ok (US_James preset + transcript cloning, weights auto-download from HF on first use)"
else
    echo "ming: already installed"
fi

# --- Ming-3.0-tts tiny (inclusionAI, 7.9B-A1.3B MoE, preset + cloning; Linux-only) ---
echo; cyan "=== Ming-3.0-tts tiny (inclusionAI, 7.9B-A1.3B MoE, preset + cloning, Linux-only) ==="
if ! want ming_tiny; then echo "ming_tiny: skipped (not in install filter)"
elif [ ! -x venvs/ming_tiny/bin/python ]; then
    # Same repo clone as `ming` (venvs/ming/src); its own venv because upstream's
    # requirements-tiny.txt pins Python 3.10 + torch 2.7.1+cu118 + fla-core/triton.
    # cu118 is fine on Ampere (3090); ~17.5 GB VRAM in bf16.
    uv venv venvs/ming_tiny --python 3.10.15 || die "uv venv ming_tiny"
    if [ ! -d venvs/ming/src ]; then
        git clone https://github.com/inclusionAI/Ming-3.0-tts venvs/ming/src || die "git clone Ming-3.0-tts"
        git -C venvs/ming/src checkout -q e999c39 || die "pin Ming-3.0-tts e999c39"
    fi
    uv pip install --python venvs/ming_tiny/bin/python -r venvs/ming/src/requirements-tiny.txt \
        --index-strategy unsafe-best-match psutil || die "uv pip install ming_tiny requirements"
    green "ming_tiny: ok (US_James preset + transcript cloning, ~18 GB weights auto-download from HF on first use)"
else
    echo "ming_tiny: already installed"
fi

# --- Dia 1.6B (Nari Labs, Apache 2.0, dialogue + cloning) ---
echo; cyan "=== Dia 1.6B (Nari Labs, Apache 2.0, dialogue + cloning) ==="
if ! want dia; then echo "dia: skipped (not in install filter)"
elif [ ! -x venvs/dia/bin/python ]; then
    uv venv venvs/dia --python 3.11 || die "uv venv dia"
    uv pip install --python venvs/dia/bin/python "git+https://github.com/nari-labs/dia.git" soundfile numpy \
        || die "uv pip install dia from git"
    # Dia's pyproject pulls cu126 torch 2.6; on Blackwell (5090, sm_120) reinstall cu128.
    # On Mac/Linux non-CUDA, this is harmless (cu128 wheels are CPU+CUDA universal where applicable).
    uv pip install --python venvs/dia/bin/python --reinstall torch torchaudio --index-url https://download.pytorch.org/whl/cu128 \
        || die "torch cu128 for dia"
    green "dia: ok (44.1kHz output, CUDA-only on Blackwell, default voice uses fixed seed=42)"
else
    echo "dia: already installed"
fi

# --- Sesame CSM-1B (conversational speech model, in-context cloning) ---
echo; cyan "=== Sesame CSM-1B (conversational speech model, in-context cloning) ==="
if ! want sesame; then echo "sesame: skipped (not in install filter)"
elif [ ! -x venvs/sesame/bin/python ]; then
    # Native transformers support since 4.52.1.
    # MANUAL APPROVAL gating on HF - visit https://huggingface.co/sesame/csm-1b
    # and click "Ask for access". After approval, `hf auth login` enables download.
    uv venv venvs/sesame --python 3.11 || die "uv venv sesame"
    uv pip install --python venvs/sesame/bin/python "transformers>=4.52.1" accelerate soundfile numpy librosa huggingface_hub \
        || die "uv pip install sesame deps"
    green "sesame: ok (CSM-1B; HF access REQUIRED - request at https://huggingface.co/sesame/csm-1b before running)"
else
    echo "sesame: already installed"
fi

# --- MARS5-TTS (CAMB.AI, English zero-shot cloning, AGPL-3.0) ---
echo; cyan "=== MARS5-TTS (CAMB.AI, English zero-shot cloning, AGPL-3.0) ==="
if ! want mars5; then echo "mars5: skipped (not in install filter)"
elif [ ! -x venvs/mars5/bin/python ]; then
    # torch.hub loads the model - no source clone needed. AGPL-3.0 license.
    uv venv venvs/mars5 --python 3.10 || die "uv venv mars5"
    # numpy<2.0 pin: MARS5's torch.hub'd code uses np.array(obj, copy=False),
    # which was removed in NumPy 2.0 and raises ValueError at inference time.
    uv pip install --python venvs/mars5/bin/python torch torchaudio librosa vocos encodec safetensors regex soundfile "numpy<2.0" \
        || die "uv pip install mars5 deps"
    green "mars5: ok (English only, AGPL-3.0; ref audio must be 1-12s, ~1.2GB weights auto-download on first run)"
else
    echo "mars5: already installed"
fi

# --- Soprano 80M (ekwek1, Apache 2.0, predefined voice, 32kHz) ---
echo; cyan "=== Soprano 80M (ekwek1, Apache 2.0, predefined voice, 32kHz) ==="
if ! want soprano; then echo "soprano: skipped (not in install filter)"
elif [ ! -x venvs/soprano/bin/python ]; then
    uv venv venvs/soprano --python 3.11 || die "uv venv soprano"
    if [ ! -d venvs/soprano/src ]; then
        git clone --depth 1 https://github.com/ekwek1/soprano venvs/soprano/src \
            || die "git clone soprano"
    fi
    uv pip install --python venvs/soprano/bin/python -e venvs/soprano/src \
        || die "uv pip install soprano source"
    uv pip install --python venvs/soprano/bin/python soundfile numpy \
        || die "uv pip install soprano deps"
    # On CUDA Linux/Windows, reinstall cu128 torch for Blackwell; on Mac, default torch is fine.
    # uv pip install --python venvs/soprano/bin/python --reinstall torch torchaudio --index-url https://download.pytorch.org/whl/cu128
    green "soprano: ok (~80M params, Apache 2.0, predefined voice, 32kHz, English only; weights auto-download from ekwek/Soprano-1.1-80M on first use)"
else
    echo "soprano: already installed"
fi

# --- Sopro V2 Turbo 120M (Apache-2.0, zero-shot cloning, offline + streaming) ---
echo; cyan "=== Sopro V2 Turbo 120M (Apache-2.0, zero-shot cloning, offline + streaming) ==="
if ! want sopro; then echo "sopro: skipped (not in install filter)"
elif [ ! -x venvs/sopro/bin/python ]; then
    uv venv venvs/sopro --python 3.11 || die "uv venv sopro"
    # Pin exactly: v2 shipped five patch releases in its first 11 hours. 2.2.0 is a
    # HARD floor, not just a pin -- the current HF artifacts (unified Vocos) fail to
    # load on <=2.1.1, which still expects vocoder_streaming.safetensors. On Linux,
    # PyPI torch is already CUDA-enabled, so no Windows-style reinstall is needed.
    uv pip install --python venvs/sopro/bin/python "sopro==2.2.0" \
        || die "uv pip install sopro"
    green "sopro: ok (120M, 24kHz, wav-only cloning; offline + streaming weights auto-download on first use)"
else
    echo "sopro: already installed"
fi

# --- MOSS-TTS-Nano 100M (OpenMOSS/MOSI.AI, Apache 2.0, zero-shot cloning, 48kHz) ---
echo; cyan "=== MOSS-TTS-Nano 100M (OpenMOSS/MOSI.AI, Apache 2.0, zero-shot cloning, 48kHz) ==="
if ! want moss_tts_nano; then echo "moss_tts_nano: skipped (not in install filter)"
elif [ ! -x venvs/moss_tts_nano/bin/python ]; then
    # No PyPI wheel that ships the model code — install editable from source clone.
    # Upstream README recommends Python 3.12. The package's pyproject exposes
    # both the `moss_tts_nano` package + top-level py-modules (infer, app, ...),
    # so an editable install also makes `from moss_tts_nano.defaults import ...`
    # and `import infer` available at the repo root.
    uv venv venvs/moss_tts_nano --python 3.12 || die "uv venv moss_tts_nano"
    if [ ! -d venvs/moss_tts_nano/src ]; then
        git clone --depth 1 https://github.com/OpenMOSS/MOSS-TTS-Nano venvs/moss_tts_nano/src \
            || die "git clone MOSS-TTS-Nano"
    fi
    uv pip install --python venvs/moss_tts_nano/bin/python -e venvs/moss_tts_nano/src \
        || die "uv pip install moss-tts-nano editable"
    # The README notes WeTextProcessing + pynini are optional (the runner sets
    # enable_wetext_processing=0 to skip them). Pynini has wheels on Mac/Linux
    # but we deliberately skip the WeTextProcessing dep for cross-platform parity
    # with the Windows path — the upstream "normalize_tts_text" robust cleanup
    # is still applied at inference.
    uv pip install --python venvs/moss_tts_nano/bin/python soundfile numpy \
        || die "uv pip install moss_tts_nano deps"
    # On CUDA Linux, swap in cu128 wheels for Blackwell; on Mac/CPU-only the default torch is fine.
    # Pin torch == 2.8.0: torch 2.9+ routes torchaudio.load() through torchcodec, whose
    # libtorchcodec*.dll needs FFmpeg shared DLLs on PATH. Linux usually ships those
    # via apt but Windows doesn't; we pin globally so the venv layout matches across rigs.
    # uv pip install --python venvs/moss_tts_nano/bin/python --reinstall "torch==2.8.0" "torchaudio==2.8.0" --index-url https://download.pytorch.org/whl/cu128
    green "moss_tts_nano: ok (~100M params, 48kHz, voice cloning; weights auto-download from OpenMOSS-Team/MOSS-TTS-Nano on first use)"
else
    echo "moss_tts_nano: already installed"
fi

# --- MOSS-TTS flagship (OpenMOSS, Apache 2.0, 8B Qwen3-backbone zero-shot cloning, 20 langs) ---
echo; cyan "=== MOSS-TTS flagship (OpenMOSS, Apache 2.0, 8B Qwen3-backbone zero-shot cloning, 20 langs) ==="
if ! want moss_tts; then echo "moss_tts: skipped (not in install filter)"
elif [ ! -x venvs/moss_tts/bin/python ]; then
    # Source-clone install — upstream pins torch==2.9.1+cu128 + transformers==5.0.0
    # via the [torch-runtime] extra. Python 3.12 per upstream README.
    uv venv venvs/moss_tts --python 3.12 || die "uv venv moss_tts"
    if [ ! -d venvs/moss_tts/src ]; then
        git clone --depth 1 https://github.com/OpenMOSS/MOSS-TTS venvs/moss_tts/src \
            || die "git clone MOSS-TTS"
    fi
    # `.[torch-runtime]` pulls torch==2.9.1+cu128, torchaudio==2.9.1+cu128,
    # torchcodec, transformers==5.0.0 from the pytorch cu128 index.
    # moss-tts[torch-runtime] pins tqdm==4.67.1, which only exists on PyPI — but
    # uv's default first-index-wins strategy resolves tqdm against the cu128 index
    # (where torch lives) and refuses to fall back. unsafe-best-match lets uv pick
    # tqdm 4.67.1 from PyPI. Both indexes are trusted here, so it's safe.
    uv pip install --python venvs/moss_tts/bin/python \
        --extra-index-url https://download.pytorch.org/whl/cu128 \
        --index-strategy unsafe-best-match \
        -e "venvs/moss_tts/src[torch-runtime]" \
        || die "uv pip install moss-tts torch-runtime"
    uv pip install --python venvs/moss_tts/bin/python soundfile \
        || die "uv pip install moss_tts deps"
    # Pin torch == 2.8.0: 2.9+ routes torchaudio.load() through torchcodec, which
    # needs FFmpeg shared DLLs (no Windows wheels). 2.8.0 still uses soundfile.
    uv pip install --python venvs/moss_tts/bin/python --reinstall "torch==2.8.0" "torchaudio==2.8.0" --index-url https://download.pytorch.org/whl/cu128 \
        || die "uv pip install moss_tts torch 2.8.0 pin"
    green "moss_tts: ok (8B Qwen3 backbone, 20 langs, 24kHz, voice cloning; ~16GB weights auto-download from OpenMOSS-Team/MOSS-TTS on first use)"
else
    echo "moss_tts: already installed"
fi

# --- Echo-TTS (Jordan Darefsky, CC-BY-NC-SA-4.0, DiT flow-matching, 44.1k, zero-shot cloning) ---
echo; cyan "=== Echo-TTS (Jordan Darefsky, DiT + Fish S1-DAC, 44.1k, cloning, CUDA-only) ==="
if ! want echo; then echo "echo: skipped (not in install filter)"
elif [ ! -x venvs/echo/bin/python ]; then
    # Source-clone install: inference.py/model.py/autoencoder.py/samplers.py are imported
    # from the tree (no pip package). requirements.txt pins torch>=2.9.1 + torchcodec>=0.8.1.
    uv venv venvs/echo --python 3.12 || die "uv venv echo"
    if [ ! -d venvs/echo/src ]; then
        git clone --depth 1 https://github.com/jordandare/echo-tts venvs/echo/src \
            || die "git clone echo-tts"
    fi
    # The model + autoencoder are pure torch (SDPA built-in, no flash_attn). We
    # deliberately DROP upstream's torchaudio + torchcodec deps: torchcodec routes
    # audio decode through FFmpeg shared libs and only supports FFmpeg 4-7, but this
    # box has FFmpeg 8 (linuxbrew); and the torch>=2.9 resolution lands on a torch
    # whose matching torchaudio wheel is ABI-broken. Neither is needed — inference.py
    # imports them at module level (the runner stubs both in sys.modules) and the only
    # real use (load_audio's torchcodec decode) is reimplemented in the runner via
    # soundfile + librosa. gradio (UI-only) is skipped too. librosa/scipy land via the
    # shared NAQ-deps step below.
    uv pip install --python venvs/echo/bin/python \
        --extra-index-url https://download.pytorch.org/whl/cu128 \
        --index-strategy unsafe-best-match \
        torch huggingface-hub numpy safetensors einops soundfile \
        || die "uv pip install echo-tts deps"
    green "echo: ok (echo-tts-base + fish-s1-dac-min weights auto-download from HF on first run; CUDA-only, bf16 DiT ~12GB)"
else
    echo "echo: already installed"
fi

# --- Breeze TTS 2 (RESONIA, BreezeBlue Research NC, 3.47B CSM-style + mimi, 24k, cloning) ---
echo; cyan "=== Breeze TTS 2 (RESONIA, 3.47B CSM-style + kyutai/mimi, 24k, cloning, CUDA-only) ==="
if ! want breeze_tts2; then echo "breeze_tts2: skipped (not in install filter)"
elif [ ! -x venvs/breeze_tts2/bin/python ]; then
    # Source-clone install: models/ + breeze_infer/ are imported from the tree.
    # NO vLLM and NO flash-attn. Upstream's optional fast path wants both; the eager
    # path this bench runs needs neither, and skipping them keeps the install identical
    # across Linux and Windows. The checkpoint ships trust_remote_code modeling code,
    # so transformers is pinned EXACTLY -- a free resolve loads the weights and then
    # breaks inside generation, far from the error site.
    uv venv venvs/breeze_tts2 --python 3.11 || die "uv venv breeze_tts2"
    if [ ! -d venvs/breeze_tts2/src/breeze-tts ]; then
        git clone https://github.com/breezeblue-ai/breeze-tts venvs/breeze_tts2/src/breeze-tts \
            || die "git clone breeze-tts"
        git -C venvs/breeze_tts2/src/breeze-tts checkout ca632ce || die "pin breeze-tts"
    fi
    # PyPI torch is already CUDA-enabled on Linux, and triton is a real wheel here
    # (Windows needs triton-windows), so this is one resolve rather than a torch-last pass.
    # PIN torch AND torchaudio to the SAME version, both from the cu128 index. torchaudio
    # arrives transitively (qwen-tts), and with a bare `torch` + unsafe-best-match the
    # resolver takes torch from PyPI (2.13.0, cu130) while torchaudio comes off the cu128
    # extra index at 2.11.0 -- an ABI mismatch that does NOT fail at install time. It fails
    # at load with `OSError: Could not load this library: .../_torchaudio.abi3.so`, which
    # reads like a corrupt wheel rather than a version skew. Hit on the Linux-3090
    # 2026-08-27. 2.11.0 is also what install.ps1 floors Windows at (`torch>=2.11.0`).
    uv pip install --python venvs/breeze_tts2/bin/python \
        --extra-index-url https://download.pytorch.org/whl/cu128 \
        --index-strategy unsafe-best-match \
        "torch==2.11.0" "torchaudio==2.11.0" "transformers==4.57.3" "qwen-tts==0.1.1" \
        huggingface-hub numpy safetensors soundfile librosa accelerate \
        || die "uv pip install breeze-tts deps"
    # ~6.97 GB to a local dir (not the HF cache) -- the runner loads from this path.
    if [ ! -f venvs/breeze_tts2/src/Breeze-TTS-2/config.json ]; then
        venvs/breeze_tts2/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('BreezeBlue/Breeze-TTS-2', local_dir='venvs/breeze_tts2/src/Breeze-TTS-2')" \
            || die "download Breeze-TTS-2 weights"
    fi
    green "breeze_tts2: ok (CUDA-only, bf16; the runner rewrites the checkpoint's pinned flash_attention_2 to sdpa -- see runners/breeze_tts2_runner.py)"
else
    echo "breeze_tts2: already installed"
fi

# --- MiraTTS (Yatharth Sharma, MIT, 0.5B LLM-TTS + FastBiCodec, 48k, zero-shot cloning) ---
echo; cyan "=== MiraTTS (Yatharth Sharma, 0.5B LLM-TTS + FastBiCodec, 48k, cloning, CUDA-only) ==="
if ! want miratts; then echo "miratts: skipped (not in install filter)"
elif [ ! -x venvs/miratts/bin/python ]; then
    # pip package (project name FastNeuTTS). Pulls lmdeploy (TurboMind) + the author's
    # git deps ncodec (FastBiCodec) + fastaudiosr (FlashSR 48k upsampler) + onnxruntime-gpu.
    # omegaconf + torchaudio are needed by the codec/FlashSR upsampler but under-declared
    # upstream (lmdeploy pulls torch but not torchaudio) — add them explicitly, else the
    # runner dies at import with "No module named 'torchaudio'".
    # On Linux the PyPI torch lmdeploy pulls is already CUDA-enabled (no cu128 swap needed,
    # unlike Windows); the 3090 (Ampere) is within lmdeploy's documented GPU support.
    uv venv venvs/miratts --python 3.12 || die "uv venv miratts"
    uv pip install --python venvs/miratts/bin/python \
        "git+https://github.com/ysharma3501/MiraTTS.git" soundfile omegaconf torchaudio \
        || die "uv pip install MiraTTS"
    green "miratts: ok (YatharthS/MiraTTS + FastBiCodec + FlashSR weights auto-download from HF on first run; CUDA-only, lmdeploy TurboMind)"
else
    echo "miratts: already installed"
fi

# --- OuteTTS 1.0 1B (edwko/OuteAI, CC-BY-NC-SA-4.0 + Llama-3.2, DAC, cloning + presets) ---
echo; cyan "=== OuteTTS 1.0 1B (edwko/OuteAI, Llama-3.2-1B, DAC, 44.1k, cloning + presets) ==="
if ! want outetts; then echo "outetts: skipped (not in install filter)"
elif [ ! -x venvs/outetts/bin/python ]; then
    # HF/transformers backend (no llama.cpp compile) -> needs accelerate. The runner
    # monkeypatches torchaudio.load/save -> soundfile to dodge torchcodec; torchvision
    # must match torch or transformers' lazy Llama import dies on torchvision::nms.
    uv venv venvs/outetts --python 3.12 || die "uv venv outetts"
    uv pip install --python venvs/outetts/bin/python outetts soundfile accelerate \
        || die "uv pip install outetts"
    green "outetts: ok (Llama-OuteTTS-1.0-1B + DAC weights auto-download from HF on first run; HF backend, both preset voices and wav cloning)"
else
    echo "outetts: already installed"
fi

# --- Parler-TTS Mini v1 (parler-tts, Apache-2.0, description-controlled, DAC 44.1k) ---
echo; cyan "=== Parler-TTS Mini v1 (parler-tts, Apache-2.0, English, 44.1k, default-voice via description) ==="
if ! want parler; then echo "parler: skipped (not in install filter)"
elif [ ! -x venvs/parler/bin/python ]; then
    # git package (no PyPI release tracks the current model code). Pulls transformers +
    # descript-audio-codec + sentencepiece; accelerate for device_map. Linux PyPI torch
    # is CUDA-enabled, so no cu128 reinstall needed here.
    uv venv venvs/parler --python 3.11 || die "uv venv parler"
    uv pip install --python venvs/parler/bin/python "git+https://github.com/huggingface/parler-tts.git" soundfile accelerate \
        || die "uv pip install parler-tts"
    green "parler: ok (parler-tts-mini-v1 weights auto-download from HF on first run; English, 44.1k)"
else
    echo "parler: already installed"
fi

# --- MeloTTS-English (myshell-ai, MIT, VITS predefined voice, 44.1k) ---
echo; cyan "=== MeloTTS-English (myshell-ai, MIT, VITS predefined voice, EN-US, 44.1k) ==="
if ! want melotts; then echo "melotts: skipped (not in install filter)"
elif [ ! -x venvs/melotts/bin/python ]; then
    # git package + `unidic download` (dictionary loaded at tokenizer import). melo imports
    # all language modules at `from melo.api import TTS` (pyopenjtalk/mecab build cleanly on
    # Linux, unlike Windows). Linux PyPI torch is CUDA-enabled — no cu128 reinstall.
    uv venv venvs/melotts --python 3.11 || die "uv venv melotts"
    uv pip install --python venvs/melotts/bin/python "git+https://github.com/myshell-ai/MeloTTS.git" soundfile \
        || die "uv pip install melotts"
    venvs/melotts/bin/python -m unidic download || die "unidic download"
    green "melotts: ok (MeloTTS-English weights auto-download from HF on first run; EN-US speaker, 44.1k, predefined voice)"
else
    echo "melotts: already installed"
fi

# --- LFM2.5-Audio-1.5B (Liquid AI, LFM Open License v1.0, omni S2S -> TTS mode, 4 preset voices, 24k) ---
echo; cyan "=== LFM2.5-Audio-1.5B (Liquid AI, omni S2S — TTS mode, 4 preset voices, 24k) ==="
if ! want lfm2_audio; then echo "lfm2_audio: skipped (not in install filter)"
elif [ ! -x venvs/lfm2_audio/bin/python ]; then
    # liquid-audio needs Python >=3.12 (NOT 3.11). Linux PyPI torch is CUDA-enabled — no
    # cu128 reinstall. flash-attn optional (torch-SDPA fallback) — skip it. Install ONLY
    # liquid-audio (it pulls librosa/soundfile/numpy + torch); passing numpy explicitly
    # backtracks numba->0.53 which rejects py3.12. Single-process; benches the TTS mode only.
    uv venv venvs/lfm2_audio --python 3.12 || die "uv venv lfm2_audio"
    uv pip install --python venvs/lfm2_audio/bin/python liquid-audio || die "uv pip install liquid-audio"
    green "lfm2_audio: ok (LFM2.5-Audio-1.5B weights auto-download from HF on first run; English, 24k, 4 preset voices, no cloning)"
else
    echo "lfm2_audio: already installed"
fi

# --- LFM3-Audio-2B (Liquid AI, LFM Open License v1.0, omni audio -> TTS mode, female/male voices, 24k) ---
echo; cyan "=== LFM3-Audio-2B (Liquid AI, omni audio — TTS mode, female/male voices, 24k) ==="
if ! want lfm3_audio; then echo "lfm3_audio: skipped (not in install filter)"
elif [ ! -x venvs/lfm3_audio/bin/python ]; then
    # Stock transformers + trust_remote_code (no liquid-audio package). transformers pinned
    # exactly to the card's 5.20.2 floor. Linux PyPI torch is CUDA-enabled — no reinstall.
    uv venv venvs/lfm3_audio --python 3.12 || die "uv venv lfm3_audio"
    uv pip install --python venvs/lfm3_audio/bin/python "transformers==5.20.2" torch torchaudio accelerate librosa soundfile || die "uv pip install lfm3_audio deps"
    green "lfm3_audio: ok (LFM3-Audio-2B weights, 4 GB, auto-download from HF on first run; en/fr/es benched, 24k, no cloning)"
else
    echo "lfm3_audio: already installed"
fi

# --- Higgs Audio v3 TTS (Boson AI, Research/Non-Commercial, ~4B) — SERVER-BACKED, LINUX-ONLY ---
#
# Unlike every other model here, Higgs v3 is NOT a venv install: its only supported
# inference path is a Docker container running an HTTP server (the v3 checkpoint ships no
# modeling_*.py and the higgs_multimodal_qwen3 class isn't in stock transformers). This
# stanza creates ONLY the thin HTTP-client venv (requests + soundfile + numpy, no torch).
#
# DOCKER SERVER PREREQUISITE (run manually, once, before benching higgs_v3) — Linux + CUDA:
#   1. Accept the model terms on https://huggingface.co/bosonai/higgs-audio-v3-tts-4b and
#      export HF_TOKEN=hf_xxxxxxxx  (the download is HF-gated).
#   2. docker pull lmsysorg/sglang-omni:dev
#   3. Bind-mount the repo at its SAME absolute path so cloning's reference audio_path
#      resolves inside the container:
#        docker run -it --gpus all --shm-size 32g --ipc host --network host --privileged \
#          -v "$(pwd)":"$(pwd)" -w "$(pwd)" -e HF_TOKEN=$HF_TOKEN \
#          lmsysorg/sglang-omni:dev /bin/zsh
#   4. Inside the container:
#        git clone https://github.com/sgl-project/sglang-omni.git && cd sglang-omni
#        uv venv .venv -p 3.12 && source .venv/bin/activate && uv pip install -v -e .
#        hf download bosonai/higgs-audio-v3-tts-4b
#        sgl-omni serve --model-path bosonai/higgs-audio-v3-tts-4b --port 8000
#   Smoke-test:  curl -X POST http://localhost:8000/v1/audio/speech \
#                  -H "Content-Type: application/json" \
#                  -d '{"input":"Open the browser and read my email."}' --output /tmp/h.wav
# License: Research/Non-Commercial — benchmarking + publishing sample clips is explicitly
# permitted. The model weights are NOT downloaded by this script (they live in the container).
echo; cyan "=== Higgs Audio v3 TTS (Boson AI, server-backed client venv only — Linux-only) ==="
if ! want higgs_v3; then echo "higgs_v3: skipped (not in install filter)"
elif [ ! -x venvs/higgs_v3/bin/python ]; then
    uv venv venvs/higgs_v3 --python 3.11 || die "uv venv higgs_v3"
    uv pip install --python venvs/higgs_v3/bin/python requests soundfile numpy \
        || die "uv pip install higgs_v3 client"
    green "higgs_v3: ok (HTTP client only — start the sgl-omni Docker server before benching; see comment above)"
else
    echo "higgs_v3: already installed (client venv; remember to start the sgl-omni Docker server)"
fi

# --- MioTTS (Aratako, LLM-codec TTS) — SERVER-BACKED, LINUX-ONLY (reuses the box's llama.cpp) ---
#
# MioTTS is NOT a single-process venv: a base LLM (GGUF) emits MioCodec tokens that a
# MioCodec torch model decodes to a 44.1 kHz wav. Inference is TWO standing servers; this
# stanza creates ONLY the thin HTTP-client venv (requests + soundfile + numpy, no torch).
# The two sizes (0.1b/0.6b) share this client venv + runner; --variant is labeling only.
#
# SERVER PREREQUISITES (run manually, once per size, before benching) — Linux + CUDA:
#   1. LLM server — reuse the box's llama.cpp (hosts ONE GGUF at a time):
#        llama-server -hf Aratako/MioTTS-GGUF -hff MioTTS-0.6B-BF16.gguf -c 8192 \
#          --cont-batching --batch_size 8 --port 8000
#      (0.1B: -hff MioTTS-0.1B-BF16.gguf — restart the server to switch sizes, one per pass.)
#   2. MioTTS REST orchestrator (clone the inference repo into venvs/miotts/src; uv sync):
#        git clone https://github.com/Aratako/MioTTS-Inference venvs/miotts/src
#        ( cd venvs/miotts/src && uv sync )      # pulls torch + MioCodec deps
#        venvs/miotts/src/.venv/bin/python venvs/miotts/src/run_server.py \
#          --llm-base-url http://localhost:8000/v1 --port 8001
#      (downloads MioCodec-25Hz-44.1kHz-v2 on first run; --device cuda.)
#   Smoke-test:  curl -X POST http://localhost:8001/v1/tts -H "Content-Type: application/json" \
#                  -d '{"text":"The quick brown fox.","reference":{"type":"base64","data":"<b64 wav>"},"output":{"format":"wav"}}' \
#                  --output /tmp/m.wav
# Licenses: code MIT; weights — 0.6B Apache-2.0, 0.1B Falcon-LLM. The GGUFs + MioCodec are
# downloaded by the servers above, NOT by this script. See docs/known-issues.md.
echo; cyan "=== MioTTS (Aratako, server-backed client venv only — Linux-only) ==="
if ! want miotts_01b && ! want miotts_06b; then echo "miotts: skipped (not in install filter)"
elif [ ! -x venvs/miotts/bin/python ]; then
    uv venv venvs/miotts --python 3.11 || die "uv venv miotts"
    uv pip install --python venvs/miotts/bin/python requests soundfile numpy \
        || die "uv pip install miotts client"
    green "miotts: ok (HTTP client only — start the llama.cpp + MioTTS REST servers before benching; see comment above)"
else
    echo "miotts: already installed (client venv; remember to start the LLM + MioTTS REST servers)"
fi

# --- DramaBox (Resemble AI, LTX-2 Community/NC, LTX-2.3 3.3B audio DiT, 48k, dialogue + cloning, CUDA-only) ---
echo; cyan "=== DramaBox (Resemble AI, LTX-2.3 audio DiT, 48k, dialogue + cloning, CUDA-only) ==="
if ! want dramabox; then echo "dramabox: skipped (not in install filter)"
elif [ ! -x venvs/dramabox/bin/python ]; then
    # Source repo (no PyPI): the runner imports src.inference_server.TTSServer from the
    # cloned tree (venvs/dramabox/src). Unlike Windows, Linux PyPI torch==2.8.0 is
    # CUDA-enabled (Ampere/3090 fine) so there's NO cu128 swap — install requirements.txt
    # as-is. bitsandbytes powers the 4-bit Gemma-3-12B text encoder. The optional RE-USE
    # ref-denoise deps (mamba-ssm/causal-conv1d) are skipped (denoise_ref defaults off).
    # Weights (~16 GB: DiT + audio-components + Gemma) auto-download from HF on first run;
    # ~18 GB VRAM peak (audio-only mode frees LTX's video stack) -> fits the 3090.
    uv venv venvs/dramabox --python 3.11 || die "uv venv dramabox"
    if [ ! -d venvs/dramabox/src ]; then
        git clone --depth 1 https://github.com/resemble-ai/DramaBox venvs/dramabox/src \
            || die "git clone DramaBox"
    fi
    uv pip install --python venvs/dramabox/bin/python -r venvs/dramabox/src/requirements.txt \
        || die "uv pip install dramabox"
    green "dramabox: ok (LTX-2.3 audio DiT + audio-components + Gemma-3-12B-4bit auto-download from HF on first run; CUDA-only, 48k, ~18GB VRAM)"
else
    echo "dramabox: already installed"
fi

# --- ZONOS3-Small (Zyphra, Apache-2.0, 61B MoE / 3.9B active, experts in RAM, 44.1k, cloning, CUDA-only) ---
echo; cyan "=== ZONOS3-Small (Zyphra, MoE experts in RAM, cloning, CUDA-only) ==="
if ! want zonos3_small; then echo "zonos3_small: skipped (not in install filter)"
elif [ ! -f venvs/zonos3_small/.install-complete ]; then
    # transformers is pinned to a main commit: no release has zonos3_small yet. ~43 GB of weights;
    # 33 GB of system RAM is pinned (peak process RSS 36 GB on Windows) and VRAM peaks at ~18 GB.
    uv venv venvs/zonos3_small --python 3.12 --allow-existing || die "uv venv zonos3_small"
    uv pip install --python venvs/zonos3_small/bin/python torch==2.11.0 torchaudio==2.11.0 \
        "transformers @ https://github.com/huggingface/transformers/archive/fe275240f1d891e3411c1d688cfeb14dab5f3a6e.zip" \
        accelerate soundfile psutil numpy huggingface-hub jinja2 || die "uv pip install zonos3_small"
    venvs/zonos3_small/bin/python scripts/fetch_zonos3_small.py models/zonos3_small || die "zonos3_small weights"
    echo "transformers fe27524 / weights 3920981" > venvs/zonos3_small/.install-complete
    green "zonos3_small: ok (CUDA-only, 44.1k)"
else
    echo "zonos3_small: already installed"
fi

# --- Fish Audio Drama 3 via ComfyUI-Drama3 port (Fish research license, 35.9B MoE / 3B active, 44.1k, cloning, CUDA-only) ---
echo; cyan "=== Fish Audio Drama 3 (ComfyUI-Drama3 port, MoE experts in RAM, cloning, CUDA-only) ==="
if ! want drama3; then echo "drama3: skipped (not in install filter)"
elif [ ! -x venvs/drama3/bin/python ]; then
    # Third-party port (PedroMarinhoDev/ComfyUI-Drama3, GPL-3); Fish ships Drama 3 only as an
    # SGLang-Omni server. ComfyUI lives inside the venv and is imported as a library; pins and
    # deps are applied below. Linux PyPI torch is CUDA-enabled (Ampere/3090 fine), so no cu128 swap.
    uv venv venvs/drama3 --python 3.12 || die "uv venv drama3"
    if [ ! -d venvs/drama3/ComfyUI ]; then
        git clone https://github.com/comfyanonymous/ComfyUI venvs/drama3/ComfyUI || die "git clone ComfyUI"
        git clone https://github.com/PedroMarinhoDev/ComfyUI-Drama3 venvs/drama3/ComfyUI/custom_nodes/ComfyUI-Drama3 \
            || die "git clone ComfyUI-Drama3"
    fi
    # Two explicit downloads, never one `--include A B` (silently skipped a file for AuK).
    REV=9063c072019aa578895e51adb5489c6cd2c834b0
    hf download PedroMarinhoDev/Drama-3-ComfyUI drama3_codec.safetensors --revision $REV --local-dir models/drama3 \
        || die "drama3 codec"
else
    echo "drama3: venv present"
fi
# Pins, outside the venv guard so existing installs move too: port 8cb3c64 (2026-10-25: NVRTC
# expert kernels + CUDA-graph decode, ~4x faster; stall retry) on ComfyUI v0.42.5, the newest
# release before that commit. Both pinned: the runner's numbers describe exactly this code.
# Keyed on a stamp of the applied pins, not the port's HEAD: a fresh clone of the port's main
# can already sit at the pin while ComfyUI and the deps are still unset.
DRAMA3_PORT=8cb3c64379d4988b9693cae9f3436b8fd54b22ad
DRAMA3_STAMP="port=$DRAMA3_PORT comfyui=v0.42.5"
if want drama3 && [ -d venvs/drama3/ComfyUI/custom_nodes/ComfyUI-Drama3 ] \
        && [ "$(cat venvs/drama3/.drama3-pins 2>/dev/null)" != "$DRAMA3_STAMP" ]; then
    git -C venvs/drama3/ComfyUI fetch -q --tags origin && git -C venvs/drama3/ComfyUI checkout -q v0.42.5 \
        || die "ComfyUI v0.42.5"
    git -C venvs/drama3/ComfyUI/custom_nodes/ComfyUI-Drama3 fetch -q origin \
        && git -C venvs/drama3/ComfyUI/custom_nodes/ComfyUI-Drama3 checkout -q $DRAMA3_PORT || die "ComfyUI-Drama3 pin"
    uv pip install --python venvs/drama3/bin/python -r venvs/drama3/ComfyUI/requirements.txt soundfile \
        || die "uv pip install drama3"
    echo "$DRAMA3_STAMP" > venvs/drama3/.drama3-pins
    green "drama3: ok (port 8cb3c64 on ComfyUI v0.42.5; CUDA-only, 44.1k)"
fi
# LM weights, outside the venv guard so pre-2026-10-29 installs pick them up too: Fish @
# 78e5ab7 (2026-10-29 re-upload; Pedro's file is the ORIGINAL upload), repacked with the
# port's own converter (lossless FP8 copy). The repack holds ~40 GB in RAM.
if want drama3 && [ -x venvs/drama3/bin/python ] && [ ! -f models/drama3/drama3_fp8experts_bf16_78e5ab7.safetensors ]; then
    hf download fishaudio/drama-3 --revision 78e5ab79e49aa9a25abe8799eff2c4d73a1c3216 --local-dir models/drama3-original-78e5ab7 \
        || die "drama3 Fish weights @ 78e5ab7"
    venvs/drama3/bin/python scripts/drama3_convert.py models/drama3-original-78e5ab7 models/drama3/drama3_fp8experts_bf16_78e5ab7.safetensors \
        || die "drama3 FP8 repack"
fi

# --- dots.tts (rednote-hilab, Apache-2.0, 2B continuous AR TTS, 48k, cloning + default voice, CUDA-only) ---
echo; cyan "=== dots.tts (rednote-hilab, 2B continuous AR TTS, 48k, cloning, CUDA-only) ==="
if ! want dots_tts; then echo "dots_tts: skipped (not in install filter)"
elif [ ! -x venvs/dots_tts/bin/python ]; then
    # pip package `dots_tts`, installed editable from the cloned tree (venvs/dots_tts/src);
    # the runner does `from dots_tts.runtime import DotsTtsRuntime`. Upstream pins torch==2.8.0
    # via constraints/recommended.txt — Linux PyPI torch 2.8.0 is cu128 (Ampere/3090 fine) so
    # there's NO torch swap here. soundfile/numpy arrive via those constraints. Weights
    # (rednote-hilab/dots.tts-soar, the SCA flagship, ~2B bf16) snapshot-download from HF on
    # first run. CUDA-only (bf16 backbone), 48 kHz. Multilingual (runs the FR prompt).
    uv venv venvs/dots_tts --python 3.11 || die "uv venv dots_tts"
    if [ ! -d venvs/dots_tts/src ]; then
        git clone --depth 1 https://github.com/rednote-hilab/dots.tts venvs/dots_tts/src \
            || die "git clone dots.tts"
    fi
    uv pip install --python venvs/dots_tts/bin/python -e venvs/dots_tts/src \
        -c venvs/dots_tts/src/constraints/recommended.txt \
        || die "uv pip install dots_tts"
    green "dots_tts: ok (2B continuous AR TTS; dots.tts-soar weights auto-download from HF on first run; CUDA-only, 48k)"
else
    echo "dots_tts: already installed"
fi

# --- Zonos2 (Zyphra, Apache-2.0, 8B MoE/~900M active, 44.1k, zero-shot cloning, CUDA/Linux only) ---
echo; cyan "=== Zonos2 (Zyphra, 8B MoE/~900M active, 44.1k, cloning, Linux/CUDA-only) ==="
if ! want zonos2; then echo "zonos2: skipped (not in install filter)"
elif [ "$(uname)" != "Linux" ]; then echo "zonos2: skipped (Linux/CUDA only — compiled CUDA kernels)"
elif [ ! -x venvs/zonos2/bin/python ]; then
    uv venv venvs/zonos2 --python 3.12 || die "uv venv zonos2"
    if [ ! -d venvs/zonos2/src ]; then
        git clone --depth 1 https://github.com/Zyphra/Zonos2 venvs/zonos2/src \
            || die "git clone Zonos2"
    fi
    VIRTUAL_ENV="$(pwd)/venvs/zonos2" uv sync --project venvs/zonos2/src --active \
        || die "uv sync zonos2"
    green "zonos2: ok (Zyphra/Zonos2 weights auto-download from HF on first run; Linux/CUDA-only compiled kernels, 44.1k)"
else
    echo "zonos2: already installed"
fi

# --- Miso TTS 8B (Miso Labs, modified-MIT, Sesame-CSM arch 8.2B, 24k Mimi, cloning, CUDA-only) ---
echo; cyan "=== Miso TTS 8B (Miso Labs, Sesame-CSM arch 8.2B, 24k Mimi, cloning, CUDA-only) ==="
if ! want miso; then echo "miso: skipped (not in install filter)"
elif [ ! -x venvs/miso/bin/python ]; then
    # Source-clone import: generator.py/models.py are flat modules imported from the
    # tree (the runner adds venvs/miso/src to sys.path). Deliberately NOT pip-installed —
    # upstream pins torch==2.4.0, but the code runs on torchtune 0.6.1 + moshi 0.2.2 +
    # current transformers. On Linux the free resolve's PyPI torch is already CUDA-enabled
    # (no cu128 swap needed, unlike Windows); the 3090 (Ampere) is fine on it.
    # silentcipher (watermarking) is intentionally NOT installed — the runner stubs it.
    uv venv venvs/miso --python 3.12 || die "uv venv miso"
    if [ ! -d venvs/miso/src ]; then
        git clone --depth 1 https://github.com/MisoLabsAI/MisoTTS venvs/miso/src \
            || die "git clone MisoTTS"
    fi
    uv pip install --python venvs/miso/bin/python \
        transformers tokenizers huggingface_hub "moshi==0.2.2" torchtune "torchao==0.17.0" \
        "torch==2.7.1" "torchaudio==2.7.1" safetensors soundfile numpy sentencepiece \
        || die "uv pip install miso deps"
    green "miso: ok (MisoLabs/MisoTTS ~33GB fp32 safetensors + kyutai Mimi + unsloth/Llama-3.2-1B tokenizer auto-download from HF on first run; CUDA-only, bf16 ~16GB VRAM, 24k)"
else
    echo "miso: already installed"
fi

# --- LongCat-AudioDiT (Meituan, MIT, diffusion TTS in waveform latent space, cloning, CUDA-only) ---
echo; cyan "=== LongCat-AudioDiT (Meituan, MIT, Wav-VAE+DiT diffusion, 1B/3.5B, ZH+EN, cloning, CUDA-only) ==="
if ! want longcat; then echo "longcat: skipped (not in install filter)"
elif [ ! -x venvs/longcat/bin/python ]; then
    # Source-clone import: inference.py is NOT a pip package; the runner adds
    # venvs/longcat/src to sys.path and `import audiodit` auto-registers the model
    # with transformers (>=5.3). Deps are upstream's requirements.txt; on Linux the
    # free resolve's PyPI torch is CUDA-enabled (Ampere/3090 fine).
    uv venv venvs/longcat --python 3.12 || die "uv venv longcat"
    if [ ! -d venvs/longcat/src ]; then
        git clone --depth 1 https://github.com/meituan-longcat/LongCat-AudioDiT venvs/longcat/src \
            || die "git clone LongCat-AudioDiT"
    fi
    uv pip install --python venvs/longcat/bin/python \
        -r venvs/longcat/src/requirements.txt \
        || die "uv pip install longcat deps"
    green "longcat: ok (meituan-longcat/LongCat-AudioDiT-1B + -3.5B weights + text-encoder tokenizer auto-download from HF on first run; CUDA-only, DiT + fp16 Wav-VAE, 24k; --variant 1b|3.5b)"
else
    echo "longcat: already installed"
fi

# --- Supertonic (Supertone Inc., ONNX, 99M, 31 langs, predefined voices) ---
echo; cyan "=== Supertonic (Supertone Inc., ONNX, 99M, 31 langs, predefined voices) ==="
if ! want supertonic; then echo "supertonic: skipped (not in install filter)"
elif [ ! -x venvs/supertonic/bin/python ]; then
    # Pure-ONNX runtime; no torch dependency. ~25MB weights auto-downloaded
    # from HF (Supertone/supertonic) on first run.
    # Open-weight release is fixed-voice only; cloning lives in the hosted
    # Voice Builder / Supertone Play API.
    uv venv venvs/supertonic --python 3.11 || die "uv venv supertonic"
    uv pip install --python venvs/supertonic/bin/python supertonic soundfile psutil \
        || die "uv pip install supertonic"
    green "supertonic: ok (~99M ONNX, 31 langs, MIT code + OpenRAIL-M weights, CPU-only)"
else
    echo "supertonic: already installed"
fi

# =========================================================================
# Leaderboard-parity models — LINUX-ONLY (RED on Windows). Added 2026-05-31.
# These four are not in install.ps1; they install/run only on the Linux CUDA rig.
# =========================================================================

# --- Fish Audio S2-Pro (fishaudio/fish-speech, DualAR + DAC, 44.1k, CC-BY-NC-SA-4.0) ---
echo; cyan "=== Fish Audio S2-Pro (Linux-only, cloning) ==="
if ! want fish_s2; then echo "fish_s2: skipped (not in install filter)"
elif [ ! -x venvs/fish_s2/bin/python ]; then
    uv venv venvs/fish_s2 --python 3.12 || die "uv venv fish_s2"
    if [ ! -d venvs/fish_s2/src ]; then
        git clone --depth 1 https://github.com/fishaudio/fish-speech venvs/fish_s2/src \
            || die "git clone fish-speech"
    fi
    # fish-speech hard-deps pyaudio (live-mic only, unused by batch TTS) which needs
    # portaudio.h. No sudo on the 3090 box → linuxbrew provides it.
    if command -v brew >/dev/null 2>&1; then brew list portaudio >/dev/null 2>&1 || brew install portaudio; fi
    BREW_PREFIX="$(brew --prefix 2>/dev/null || echo /home/linuxbrew/.linuxbrew)"
    # Real `-e .` (NOT --no-deps): lets uv honor fish's pyproject override-dependencies
    # (protobuf>=3.20), which otherwise conflicts with descript-audio-codec's protobuf<3.20.
    # torch==2.8.0 is pinned by fish; the default PyPI wheel is +cu128 and runs on Ampere
    # (torch 2.8 is NOT published on cu121/cu124 — do NOT add a cu121 reinstall here).
    CPATH="$BREW_PREFIX/include:$CPATH" LIBRARY_PATH="$BREW_PREFIX/lib:$LIBRARY_PATH" \
    PKG_CONFIG_PATH="$BREW_PREFIX/lib/pkgconfig:$PKG_CONFIG_PATH" \
        uv pip install --python venvs/fish_s2/bin/python -e venvs/fish_s2/src soundfile huggingface_hub \
        || die "uv pip install fish-speech"
    green "fish_s2: ok (s2-pro weights ~11GB auto-download from HF on first run; CUDA-only, bf16 ~20GB peak)"
else
    echo "fish_s2: already installed"
fi

# --- MetaVoice-1B v0.1 (metavoiceio/metavoice-src, Apache-2.0, 48k, cloning, ≥30s ref) ---
echo; cyan "=== MetaVoice-1B v0.1 (Linux-only, cloning) ==="
if ! want metavoice; then echo "metavoice: skipped (not in install filter)"
elif [ ! -x venvs/metavoice/bin/python ]; then
    uv venv venvs/metavoice --python 3.10 || die "uv venv metavoice"
    if [ ! -d venvs/metavoice/src ]; then
        git clone --depth 1 https://github.com/metavoiceio/metavoice-src venvs/metavoice/src \
            || die "git clone metavoice"
    fi
    # DeepFilterNet (df) needs a Rust toolchain (cargo) at build time.
    command -v cargo >/dev/null 2>&1 || die "metavoice needs a Rust toolchain (cargo) for deepfilternet"
    # audiocraft → av==11.0.0 has NO usable wheel; its sdist needs FFmpeg≤6 dev headers.
    # linuxbrew's default ffmpeg is 8.x (PyAV 11 won't compile against it) → install ffmpeg@6
    # and build av against it first, so the later `-e .` finds av satisfied.
    if command -v brew >/dev/null 2>&1; then brew list ffmpeg@6 >/dev/null 2>&1 || brew install ffmpeg@6; fi
    FF6="$(brew --prefix ffmpeg@6 2>/dev/null || echo /home/linuxbrew/.linuxbrew/opt/ffmpeg@6)"
    PKG_CONFIG_PATH="$FF6/lib/pkgconfig:$PKG_CONFIG_PATH" LD_LIBRARY_PATH="$FF6/lib:$LD_LIBRARY_PATH" \
        uv pip install --python venvs/metavoice/bin/python "av==11.0.0" \
        || die "build av==11.0.0 against ffmpeg@6"
    uv pip install --python venvs/metavoice/bin/python -e venvs/metavoice/src soundfile huggingface_hub \
        || die "uv pip install metavoice"
    # torch MUST be 2.2.1 (code calls torch._inductor.config.fx_graph_cache, added in 2.2;
    # the repo's requirements.txt pin of 2.1.0 is stale). Match xformers to 2.2.x.
    uv pip install --python venvs/metavoice/bin/python --reinstall "torch==2.2.1" "torchaudio==2.2.1" \
        --index-url https://download.pytorch.org/whl/cu121 || die "torch 2.2.1 cu121 for metavoice"
    uv pip install --python venvs/metavoice/bin/python --reinstall "xformers==0.0.25" || die "xformers for metavoice"
    # Re-pin numpy<2 AFTER the torch reinstall — torch's cu121 deps pull numpy 2.x, which
    # breaks inference with "RuntimeError: Numpy is not available".
    uv pip install --python venvs/metavoice/bin/python "numpy<2" || die "numpy<2 for metavoice"
    green "metavoice: ok (1B weights ~3GB auto-download; CUDA-only ~8GB; needs ≥30s ref, e.g. reference/chris_hemsworth.wav)"
else
    echo "metavoice: already installed"
fi

# --- Step-Audio-EditX (stepfun-ai, cloning-only, Linux-only, py3.12, torch 2.9, Apache-2.0) ---
echo; cyan "=== Step-Audio-EditX (Linux-only, cloning) ==="
if ! want step_editx; then echo "step_editx: skipped (not in install filter)"
elif [ ! -x venvs/step_editx/bin/python ]; then
    # Repo requires python >=3.12,<3.14 and torch>=2.9.1. Heavy: vllm + deepspeed (compiled)
    # + bitsandbytes + funasr + onnxruntime-gpu + whisper. The liboptimus flash-attn lib is
    # optional (graceful try/except) so no extra system libs are needed.
    uv venv venvs/step_editx --python 3.12 || die "uv venv step_editx"
    if [ ! -d venvs/step_editx/src ]; then
        git clone --depth 1 https://github.com/stepfun-ai/Step-Audio-EditX venvs/step_editx/src \
            || die "git clone step-audio-editx"
    fi
    uv pip install --python venvs/step_editx/bin/python -e venvs/step_editx/src soundfile huggingface_hub \
        || die "uv pip install step-audio-editx"
    # Step pins torchcodec>=0.9.1, but uv grabs the latest (0.13) which is built
    # for a newer torch and fails with "undefined symbol: torch_from_blob" on
    # torch 2.9.1. Pin the torch-2.9-compatible 0.9.1. (Runtime also needs FFmpeg 8
    # libav*.so.60 — the runner ctypes-preloads them from linuxbrew; `brew install
    # ffmpeg` provides them on a fresh box.)
    uv pip install --python venvs/step_editx/bin/python "torchcodec==0.9.1" \
        || die "torchcodec==0.9.1 for step_editx (torch 2.9 compat)"
    green "step_editx: ok (Step-Audio-EditX ~8GB + Step-Audio-Tokenizer ~1.4GB auto-download; CUDA-only via vLLM)"
else
    echo "step_editx: already installed"
fi

# --- Fish Speech 1.5 (fishaudio, zero-shot cloning, 44.1kHz) ---
echo; cyan "=== Fish Speech 1.5 (fishaudio, zero-shot cloning, 44.1kHz) ==="
if ! want fish; then echo "fish: skipped (not in install filter)"
elif [ ! -x venvs/fish/bin/python ]; then
    # Source clone of the v1.5.0 tag. The [stable] extras are intentionally
    # SKIPPED — they pin torch<=2.4.1, incompatible with Blackwell (sm_120) which
    # needs cu128 / torch 2.7+. Install fish-speech with no extras, hard-cap
    # numpy<=1.26.4 (fish requirement), then reinstall torch cu128 LAST on CUDA
    # rigs. The runner instantiates TTSInferenceEngine directly (NOT ModelManager
    # — it has an unconditional funasr import to avoid).
    uv venv venvs/fish --python 3.10 || die "uv venv fish"
    if [ ! -d venvs/fish/src ]; then
        git clone --branch v1.5.0 https://github.com/fishaudio/fish-speech venvs/fish/src \
            || die "git clone fish-speech v1.5"
    fi
    # fish-speech pulls pyaudio, which compiles against portaudio. macOS has no
    # system portaudio — install it via Homebrew and put its headers/libs on the
    # compiler path, or the editable install fails with "'portaudio.h' file not found".
    if [ "$(uname)" = "Darwin" ]; then
        if command -v brew >/dev/null 2>&1 && brew list portaudio >/dev/null 2>&1; then
            export CPATH="$(brew --prefix portaudio)/include:${CPATH:-}"
            export LIBRARY_PATH="$(brew --prefix portaudio)/lib:${LIBRARY_PATH:-}"
        else
            yellow "fish: portaudio not found — run 'brew install portaudio' first (pyaudio build needs it)"
        fi
    fi
    uv pip install --python venvs/fish/bin/python -e venvs/fish/src \
        || die "uv pip install fish-speech (no extras)"
    uv pip install --python venvs/fish/bin/python "numpy<=1.26.4" \
        || die "uv pip install numpy<=1.26.4 (fish hard cap)"
    uv pip install --python venvs/fish/bin/python soundfile \
        || die "uv pip install fish deps"
    # torch LAST: on CUDA Linux reinstall cu128 wheels (Blackwell sm_120). The cu128
    # index ships NO macOS-arm64 wheel (resolve fails "unsatisfiable"), so on Mac keep
    # the default torch the editable install already pulled.
    if [ "$(uname)" = "Darwin" ]; then
        :  # Mac: keep the default torch wheel (CPU/MPS)
    else
        uv pip install --python venvs/fish/bin/python --reinstall torch torchaudio --index-url https://download.pytorch.org/whl/cu128 \
            || die "torch cu128 for fish (LAST)"
    fi
    uv run --python venvs/fish/bin/python -- hf download fishaudio/fish-speech-1.5 --local-dir venvs/fish/src/checkpoints/fish-speech-1.5 \
        || die "download fish-speech-1.5 weights"
    green "fish: ok"
else
    echo "fish: already installed"
fi

# --- Maya1 (maya-research, Apache 2.0, voice-description default voice, 24kHz, SNAC codec) ---
echo; cyan "=== Maya1 (maya-research, Apache 2.0, voice-description default voice, 24kHz, SNAC codec) ==="
if ! want maya1; then echo "maya1: skipped (not in install filter)"
elif [ ! -x venvs/maya1/bin/python ]; then
    # Default-voice model: no audio cloning. The voice is steered by a natural-
    # language description string; the runner uses a fixed DEFAULT_VOICE_DESC.
    # Llama-style causal LM emits flat SNAC codec tokens -> decoded by the
    # hubertsiuzdak/snac_24khz SNAC model (auto-downloads on first run alongside
    # the ~3B maya-research/maya1 weights).
    #
    # On Linux: transformers + snac, torch from the cu128 index (works on the
    # CUDA rigs; CPU fallback is fine for a non-CUDA host). On Apple Silicon the
    # transformers+SNAC stack is replaced by MLX — install `mlx-audio` instead of
    # the torch line below and the runner's device=="mps" branch loads
    # `mlx-community/maya1-4bit`. The Mac path is NOT tested here; uncomment the
    # mlx-audio install and skip the cu128 reinstall on Darwin.
    uv venv venvs/maya1 --python 3.11 || die "uv venv maya1"
    uv pip install --python venvs/maya1/bin/python "transformers>=4.50" snac soundfile numpy accelerate \
        || die "uv pip install maya1 deps"
    if [ "$(uname)" = "Darwin" ]; then
        # Apple-Silicon MLX path (untested): the runner loads mlx-community/maya1-4bit.
        uv pip install --python venvs/maya1/bin/python mlx-audio \
            || die "uv pip install mlx-audio for maya1 (Mac)"
    else
        # torch cu128 LAST (Blackwell sm_120). CPU-only hosts: harmless, falls back.
        uv pip install --python venvs/maya1/bin/python --reinstall torch torchaudio --index-url https://download.pytorch.org/whl/cu128 \
            || die "torch cu128 for maya1 (LAST)"
    fi
    green "maya1: ok"
else
    echo "maya1: already installed"
fi

# --- StyleTTS 2 (sidharthrajaram wrapper, MIT, LibriTTS, zero-shot cloning, 24kHz) ---
echo; cyan "=== StyleTTS 2 (sidharthrajaram wrapper, MIT, LibriTTS, zero-shot cloning, 24kHz) ==="
if ! want styletts2; then echo "styletts2: skipped (not in install filter)"
elif [ ! -x venvs/styletts2/bin/python ]; then
    # The `styletts2` PyPI wrapper (sidharthrajaram) uses gruut for phonemization
    # (no espeak-ng needed) and auto-downloads LibriTTS weights from HF on the
    # first StyleTTS2() call. Its dep `monotonic_align` is a Cython package: Linux
    # builds with gcc (clean), Mac needs the CommandLineTools clang — run
    # `xcode-select --install` first. On Mac also run the runner with
    # PYTORCH_ENABLE_MPS_FALLBACK=1 (some ops lack MPS kernels).
    uv venv venvs/styletts2 --python 3.11 || die "uv venv styletts2"
    uv pip install --python venvs/styletts2/bin/python styletts2 soundfile numpy \
        || die "uv pip install styletts2"
    # torch LAST: on CUDA Linux reinstall cu128 wheels (Blackwell sm_120; harmless
    # CPU fallback on non-CUDA hosts); on Mac the default torch (MPS/CPU) is fine.
    if [ "$(uname)" = "Darwin" ]; then
        :  # Mac: keep the default torch wheel
    else
        uv pip install --python venvs/styletts2/bin/python --reinstall torch torchaudio \
            --index-url https://download.pytorch.org/whl/cu128 || die "torch cu128 for styletts2 (LAST)"
    fi
    green "styletts2: ok (LibriTTS weights auto-download from HF on first use)"
else
    echo "styletts2: already installed"
fi

# --- Zonos-v0.1 transformer (Zyphra, zero-shot cloning, 44.1kHz, espeakng-loader) ---
echo; cyan "=== Zonos-v0.1 transformer (Zyphra, zero-shot cloning, 44.1kHz, espeakng-loader) ==="
if ! want zonos; then echo "zonos: skipped (not in install filter)"
elif [ ! -x venvs/zonos/bin/python ]; then
    # Transformer backbone only — do NOT install the `.[compile]` extras
    # (mamba-ssm/flash-attn are CUDA+Linux-only and unneeded for the transformer
    # variant). Zonos uses phonemizer -> espeak-ng; espeakng-loader bundles the
    # espeak-ng.so + data so no system package install is required (the runner sets
    # PHONEMIZER_ESPEAK_LIBRARY/DATA from espeakng_loader before importing zonos).
    uv venv venvs/zonos --python 3.11 || die "uv venv zonos"
    git clone https://github.com/Zyphra/Zonos venvs/zonos/src || die "clone Zonos"
    uv pip install --python venvs/zonos/bin/python -e venvs/zonos/src soundfile numpy espeakng-loader \
        || die "uv pip install zonos (transformer, no [compile])"
    # torch LAST: on CUDA Linux reinstall cu128 wheels (Blackwell sm_120). Mac is
    # CPU-only (Zonos upstream disables MPS) — keep the default torch wheel there.
    if [ "$(uname)" = "Darwin" ]; then
        :  # Mac: keep the default torch wheel (CPU; upstream disables MPS)
    else
        uv pip install --python venvs/zonos/bin/python --reinstall torch torchaudio \
            --index-url https://download.pytorch.org/whl/cu128 || die "torch cu128 for zonos (LAST)"
    fi
    green "zonos: ok (espeak-ng bundled via espeakng-loader, no system install)"
else
    echo "zonos: already installed"
fi

# --- OpenVoice v2 (myshell-ai, MeloTTS base + tone-color converter, zero-shot cloning, 22.05kHz) ---
echo; cyan "=== OpenVoice v2 (myshell-ai, MeloTTS base + tone-color converter, zero-shot cloning, 22.05kHz) ==="
if ! want openvoice; then echo "openvoice: skipped (not in install filter)"
elif [ ! -x venvs/openvoice/bin/python ]; then
    # OpenVoice v2 = MeloTTS (base TTS) + a ToneColorConverter (cloning). Python 3.11
    # (NOT 3.12 — fugashi, pulled by MeloTTS's Japanese path, has no prebuilt wheel for
    # 3.12 and the source build needs MeCab; on 3.11 wheels exist). NOTE: on Linux the
    # fugashi build may need `apt install mecab libmecab-dev` if no wheel is available;
    # that apt step is out of scope here.
    #
    # We deliberately do NOT `pip install -e` OpenVoice's setup.py: it pins
    # faster-whisper==0.9.0 -> av==10.0.0 (fails to build on Windows) plus
    # numpy==1.22 / librosa==0.9.1 / gradio that fight the MeloTTS+torch stack. The
    # runner only needs ToneColorConverter (api.py), whose deps come from MeloTTS;
    # it adds venvs/openvoice/src to sys.path, instantiates with the default watermark
    # ON (wavmark IS required — enable_watermark=False is broken upstream, see wavmark
    # note below), and calls extract_se([ref]) directly (no faster-whisper VAD). So:
    # clone for source+checkpoints, skip the editable install.
    #
    # MeloTTS English uses g2p_en (CMUdict + NLTK), NOT espeak — no espeakng-loader
    # needed. The runner pre-downloads the NLTK tables g2p_en fetches at runtime.
    uv venv venvs/openvoice --python 3.11 || die "uv venv openvoice"
    if [ ! -d venvs/openvoice/src ]; then
        git clone --depth 1 https://github.com/myshell-ai/OpenVoice venvs/openvoice/src || die "clone OpenVoice"
    fi
    uv pip install --python venvs/openvoice/bin/python "git+https://github.com/myshell-ai/MeloTTS.git" \
        || die "uv pip install MeloTTS"
    # MeloTTS may pull both mecab-python3 and python-mecab-ko; they conflict at import.
    uv pip uninstall --python venvs/openvoice/bin/python python-mecab-ko >/dev/null 2>&1 || true
    # wavmark: the ToneColorConverter's audio watermarker (loaded in its __init__;
    # enable_watermark defaults True and the False path is broken upstream — it
    # forwards the kwarg to a base __init__ that rejects it). Watermark is inaudible.
    uv pip install --python venvs/openvoice/bin/python soundfile numpy wavmark \
        || die "uv pip install openvoice deps"
    # unidic uses its OWN downloader (not pip) — fine inside a uv venv. ~1GB.
    uv run --python venvs/openvoice/bin/python -- python -m unidic download \
        || die "unidic download"
    # torch LAST: on CUDA Linux reinstall cu128 wheels (Blackwell sm_120; harmless CPU
    # fallback on non-CUDA hosts); on Mac the default torch (MPS/CPU) is fine.
    if [ "$(uname)" = "Darwin" ]; then
        :  # Mac: keep the default torch wheel
    else
        uv pip install --python venvs/openvoice/bin/python --reinstall torch torchaudio \
            --index-url https://download.pytorch.org/whl/cu128 || die "torch cu128 for openvoice (LAST)"
    fi
    uv run --python venvs/openvoice/bin/python -- hf download myshell-ai/OpenVoiceV2 --local-dir venvs/openvoice/src/checkpoints_v2 \
        || die "download OpenVoiceV2 ckpts"
    green "openvoice: ok (zero-shot tone-color cloning, 22.05kHz; MeloTTS base + ToneColorConverter)"
else
    echo "openvoice: already installed"
fi

# --- Voxtral-4B-TTS (mistralai, CC-BY-NC-4.0, 24kHz, preset voices / cloning) ---
echo; cyan "=== Voxtral-4B-TTS (mistralai, CC-BY-NC-4.0, 24kHz) ==="
if ! want voxtral; then echo "voxtral: skipped (not in install filter)"
elif [ ! -x venvs/voxtral/bin/python ]; then
    # Mac is Voxtral's primary rig: the clean path is MLX. The runner loads the
    # 4-bit community port mlx-community/Voxtral-4B-TTS-2603-mlx-4bit (~2 GB, fits
    # 16 GB) and is PRESET-VOICE-ONLY there (the mlx-audio port has no wav-cloning
    # path; a --reference cell fails cleanly). On a CUDA rig the runner's cuda
    # branch uses vllm-omni instead (in-proc Omni engine) — install that stack on
    # Linux. Windows is RED for Voxtral (no vLLM wheel).
    uv venv venvs/voxtral --python 3.12 || die "uv venv voxtral"
    if [ "$(uname)" = "Darwin" ]; then
        # Apple-Silicon MLX path (primary, hardware-tested on M4).
        # mistral-common[audio] is REQUIRED: the MLX port builds the TTS prompt
        # via the Mistral tekken speech tokenizer (encode_speech_request).
        uv pip install --python venvs/voxtral/bin/python mlx-audio "mistral-common[audio]" soundfile numpy \
            || die "uv pip install voxtral MLX deps (Mac)"
    else
        # Linux/CUDA vllm-omni path. vllm-omni declares no vllm pin; pin vllm to
        # vllm-omni's minor (0.20.x) to avoid the mismatch warning, and the deploy
        # YAML's gpu_memory_utilization may need lowering on <96 GB cards.
        uv pip install --python venvs/voxtral/bin/python "vllm>=0.20,<0.21" "vllm-omni>=0.20,<0.21" soundfile numpy \
            || die "uv pip install voxtral vllm-omni deps (Linux)"
    fi
    green "voxtral: ok"
else
    echo "voxtral: already installed"
fi

# --- Orpheus-TTS (Canopy Labs, Apache-2.0, 3B Llama + SNAC, 24kHz, preset voices) ---
echo; cyan "=== Orpheus-TTS (Canopy Labs, Apache-2.0, 3B Llama + SNAC, 24kHz) ==="
if ! want orpheus; then echo "orpheus: skipped (not in install filter)"
elif [ "$(uname)" != "Linux" ]; then echo "orpheus: skipped (Linux/CUDA only — vLLM backend, no Windows/Mac wheel)"
elif [ ! -x venvs/orpheus/bin/python ]; then
    # orpheus-speech wraps the checkpoint in a vLLM AsyncLLMEngine (CUDA-only). It
    # co-resolves a modern vllm/torch stack on its own — no manual pins needed. The
    # model repo canopylabs/orpheus-3b-0.1-ft is GATED: accept the license once at
    # https://huggingface.co/canopylabs/orpheus-3b-0.1-ft (logged in via `hf auth login`)
    # or the first run 403s. Preset-voice only (named voices, no wav cloning).
    uv venv venvs/orpheus --python 3.12 || die "uv venv orpheus"
    # soundfile: the runner writes the SNAC PCM out with it (orpheus-speech itself
    # doesn't pull it in).
    uv pip install --python venvs/orpheus/bin/python orpheus-speech soundfile \
        || die "uv pip install orpheus-speech"
    green "orpheus: ok"
else
    echo "orpheus: already installed"
fi

# --- CosyVoice 3 (FunAudioLLM, Apache-2.0, 0.5B LLM-TTS + flow-matching, 24kHz, cloning) ---
echo; cyan "=== CosyVoice 3 (FunAudioLLM, Apache-2.0, Fun-CosyVoice3-0.5B-2512, 24kHz) ==="
if ! want cosyvoice; then echo "cosyvoice: skipped (not in install filter)"
elif [ "$(uname)" != "Linux" ]; then echo "cosyvoice: skipped (Linux/CUDA only — cu121 torch / onnxruntime-gpu / tensorrt / deepspeed)"
elif [ ! -x venvs/cosyvoice/bin/python ]; then
    # Source clone (no pip pkg) + the third_party/Matcha-TTS submodule. py3.10: the
    # researcher requirements pin torch==2.3.1 (cu121), which has no cp312 wheel.
    uv venv venvs/cosyvoice --python 3.10 || die "uv venv cosyvoice"
    [ -d venvs/cosyvoice/src ] || git clone --recursive https://github.com/FunAudioLLM/CosyVoice venvs/cosyvoice/src \
        || die "git clone CosyVoice"
    # requirements.txt is fragile, in three ways:
    #   1. protobuf==4.25 isn't on the first (onnxruntime-cuda VS) feed -> uv's
    #      dependency-confusion guard refuses it. --index-strategy unsafe-best-match.
    #   2. openai-whisper's sdist build imports pkg_resources, which setuptools>=81
    #      dropped -> pin setuptools<81.
    #   3. the sdists (openai-whisper / pyworld / deepspeed) need torch+numpy present
    #      at build time -> seed torch/numpy/build-backend first, THEN install the rest
    #      with --no-build-isolation so the builds see them.
    uv pip install --python venvs/cosyvoice/bin/python --index-strategy unsafe-best-match \
        "setuptools<81" wheel cython "numpy==1.26.4" \
        --extra-index-url https://download.pytorch.org/whl/cu121 "torch==2.3.1" "torchaudio==2.3.1" \
        || die "uv pip install cosyvoice torch/build seed"
    uv pip install --python venvs/cosyvoice/bin/python --no-build-isolation --index-strategy unsafe-best-match \
        -r venvs/cosyvoice/src/requirements.txt \
        || die "uv pip install cosyvoice requirements"
    green "cosyvoice: ok"
else
    echo "cosyvoice: already installed"
fi

# --- FireRedTTS3 (Base, CUDA-only) ---
echo; cyan "=== FireRedTTS3 (Base, CUDA-only) ==="
if ! want firered3; then echo "firered3: skipped (not in install filter)"
elif [ "$(uname)" != "Linux" ]; then echo "firered3: skipped (Linux/CUDA only — flash-attn is required)"
elif [ ! -x venvs/firered3/bin/python ]; then
    uv venv venvs/firered3 --python 3.11 || die "uv venv firered3"
    # Upstream ships no tags, so pin the commit these rows were measured on.
    if [ ! -d venvs/firered3/src ]; then
        git clone https://github.com/FireRedTeam/FireRedTTS3 venvs/firered3/src || die "clone FireRedTTS3"
        git -C venvs/firered3/src checkout 7a1f3a7282ff184cc1c7f070556baaf5f08b5216 || die "pin FireRedTTS3 commit"
    fi
    # Mirror requirements.txt; seed the build tools for flash-attn's source build.
    # soundfile is NOT in upstream's requirements, but torchaudio needs *some* backend and
    # torchcodec 0.7.0 only binds FFmpeg 4-7 (libavutil.so.56-59). A box whose ffmpeg is
    # newer (linuxbrew ships 9 -> libavutil.so.61) gets zero torchaudio backends, and the
    # runner dies loading the reference wav with "Couldn't find appropriate backend to
    # handle uri". soundfile reads the house wavs directly and sidesteps the FFmpeg ABI.
    uv pip install --python venvs/firered3/bin/python torchcodec==0.7.0 transformers==5.6.2 einops==0.8.2 \
        soundfile dotenv regex wetext fasttext faster-whisper huggingface_hub setuptools wheel packaging ninja \
        || die "uv pip install firered3 deps"
    # flash-attn's non-isolated build must see the target torch stack first.
    uv pip install --python venvs/firered3/bin/python --reinstall-package torch --reinstall-package torchaudio \
        torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128 \
        || die "torch cu128 for firered3"
    uv pip install --python venvs/firered3/bin/python flash-attn==2.8.3 --no-build-isolation \
        || die "uv pip install flash-attn for firered3"
    # Base only: deliberately omit the 8.5 GB fireredtts3_instruct checkpoint.
    # NOT `hf download ... --include A B C`: argparse takes B and C as positional
    # FILENAMES, drops --include with only a UserWarning, exits 0, and the base model
    # never lands (hit for real 2026-09-15 — 3.6 GB of 12 GB, no error). The Python API
    # takes the patterns unambiguously, and uses the venv's own huggingface_hub.
    venvs/firered3/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('FireRedTeam/FireRedTTS3', revision='dcf1bdcd1b8b25b382fa84c3e34eb82e3054a610', allow_patterns=['fireredtts3_base/*','redae/*','campp/*','text_tokenizer/*'], local_dir='venvs/firered3/src/checkpoints')" \
        || die "download firered3 weights"
    green "firered3: ok"
else
    echo "firered3: already installed"
fi

# --- Tencent AuK (Base + Flash share this venv) ---
echo; cyan "=== Tencent AuK (Base + Flash share this venv) ==="
if ! want auk; then echo "auk: skipped (not in install filter)"
elif [ ! -x venvs/auk/bin/python ]; then
    uv venv venvs/auk --python 3.11 || die "uv venv auk"
    # No tags upstream and main moves fast (24 commits, last 2026-09-15) — pin the commit.
    if [ ! -d venvs/auk/src ]; then
        git clone https://github.com/Tencent-Hunyuan/AuK venvs/auk/src || die "clone AuK"
        # Pinned past upstream PR #19 (merged 2026-09-16), which replaced the model-wide
        # `model.to(torch.float32)` with `model.transformer.to(torch.float32)`. The old pin
        # upcast the bf16 Qwen encoder to fp32, costing 7.5 GiB and putting peak VRAM over
        # 24 GB -- AuK would not run on a 3090 at all. See docs/known-issues.md.
        git -C venvs/auk/src checkout 871bf3d4635c5ca0ecb6b85f3c4e29c4682a88c7 || die "pin AuK commit"
    fi
    # Core inference only, no extras. attn_backend="torch": no flash-attn.
    uv pip install --python venvs/auk/bin/python -e venvs/auk/src huggingface_hub \
        || die "uv pip install auk"
    # pyproject.toml requires torch>=2.7,<2.8. Keep default wheels on Mac.
    if [ "$(uname)" = "Darwin" ]; then
        uv pip install --python venvs/auk/bin/python torch==2.7.1 torchaudio==2.7.1 \
            || die "torch for auk (Mac)"
    else
        uv pip install --python venvs/auk/bin/python --reinstall-package torch --reinstall-package torchaudio \
            torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128 \
            || die "torch cu128 for auk (LAST)"
    fi
    # snapshot_download, not `uv run -- hf`: the latter resolves `hf` from the system
    # interpreter and leaves a stray .venv + uv.lock in the repo root.
    venvs/auk/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('tencent/AuK', revision='790742b71a4430120daf2b2099192abae449eb9f', local_dir='venvs/auk/src/ckpts/AuK')" \
        || die "download AuK weights"
    venvs/auk/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('tencent/AuK-Flash', revision='575b92f0895f75180bf2cbd35f2e176c5732b8ed', local_dir='venvs/auk/src/ckpts/AuK-Flash')" \
        || die "download AuK-Flash weights"
    # Mandatory text encoder. Licence is `qwen-research` (non-commercial) — it, not AuK's
    # MIT, is what the board's licence cell must report for the auk rows.
    venvs/auk/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-Omni-3B', revision='f75b40e3da2003cdd6e1829b1f420ca70797c34e', local_dir='venvs/auk/src/ckpts/Qwen2.5-Omni-3B')" \
        || die "download AuK text encoder"
    green "auk: ok"
else
    echo "auk: already installed"
fi

# --- scoring: objective metrics (UTMOS + WER + SIM) ----------------------------
# Central scorer (one rig scores all published clips). TWO venvs, by necessity:
#   venvs/scoring     (py3.11) — UTMOS + WER. Run: scoring.score_all
#   venvs/scoring_sim (py3.10) — SIM only.    Run: scoring.sim_pass
# SIM's canonical UniSpeech-SAT path needs fairseq 0.12.2, which only IMPORTS on
# Python <=3.10 (py3.11 trips a dataclass mutable-default error) and whose C++
# ext won't build against modern torch — so SIM is pinned to the 2022-era stack
# (torch 2.0.1 / torchaudio 2.0.2 / numpy<2) in its own venv, leaving UTMOS/WER
# untouched. See scoring/sim_pass.py.
echo; cyan "=== scoring: objective metrics (UTMOS + WER) — py3.11 ==="
if ! want scoring; then echo "scoring: skipped (not in install filter)"
elif [ ! -x venvs/scoring/bin/python ]; then
    uv venv venvs/scoring --python 3.11 || die "uv venv scoring"
    # transformers is PINNED: scoring/wer.py runs Whisper-large-v3 through it, and every
    # WER value in scoring/scores.csv is ranked against every other. An unpinned install
    # gives each rig whatever version was current the day its venv was built, so two
    # machines can silently score the same board on different decoders. 5.10.2 is what
    # Linux-3090 (the canonical scoring rig) holds and what the current board was scored on.
    uv pip install --python venvs/scoring/bin/python \
        torch torchaudio librosa soundfile numpy \
        "transformers==5.10.2" jiwer speechmos pytest \
        || die "uv pip install scoring deps"
    green "scoring: ok"
else
    echo "scoring: already installed"
fi
# Canonical seed-tts-eval SIM model code (wavlm_large SV) — shared by the SIM venv.
if want scoring_sim && [ ! -d scoring/thirdparty/UniSpeech ]; then
    git clone https://github.com/microsoft/UniSpeech scoring/thirdparty/UniSpeech \
        || die "git clone UniSpeech"
fi

echo; cyan "=== scoring SIM: cloning fidelity (UniSpeech-SAT) — py3.10 ==="
if ! want scoring_sim; then echo "scoring_sim: skipped (not in install filter)"
elif [ ! -x venvs/scoring_sim/bin/python ]; then
    uv venv venvs/scoring_sim --python 3.10 || die "uv venv scoring_sim"
    # Pinned to the era where fairseq 0.12.2 + s3prl + the SV checkpoint agree.
    uv pip install --python venvs/scoring_sim/bin/python \
        "numpy<2" "torch==2.0.1" "torchaudio==2.0.2" librosa soundfile scipy \
        "transformers==4.30.2" sentencepiece "huggingface-hub<0.20" \
        "omegaconf<2.1" "hydra-core<1.1" "antlr4-python3-runtime==4.8" \
        sacrebleu bitarray sacremoses regex cffi packaging tqdm cython \
        setuptools wheel fire tabulate portalocker colorama gdown \
        || die "uv pip install scoring_sim deps"
    uv pip install --python venvs/scoring_sim/bin/python --no-deps s3prl \
        || die "uv pip install s3prl"
    # READTHEDOCS=1 skips fairseq's C++ ext build (breaks vs modern torch); the
    # ext is not needed to load the wavlm checkpoint. --no-deps: deps are pinned above.
    READTHEDOCS=1 uv pip install --python venvs/scoring_sim/bin/python \
        --no-build-isolation --no-deps "fairseq==0.12.2" \
        || die "uv pip install fairseq (SIM)"
    green "scoring_sim: ok"
else
    echo "scoring_sim: already installed"
fi
# Canonical SIM checkpoint (WavLM-large SV, ~1.2 GB, not on HuggingFace). Fetched
# from UniSpeech's README Google-Drive link via gdown.
if [ ! -f scoring/checkpoints/wavlm_large_finetune.pth ]; then
    if [ -x venvs/scoring_sim/bin/python ]; then
        echo "Fetching SIM checkpoint wavlm_large_finetune.pth (~1.2 GB)…"
        venvs/scoring_sim/bin/python -m gdown 1-aE1NfzpRCLxA4GUxX9ITI3F9LlbtEGP \
            -O scoring/checkpoints/wavlm_large_finetune.pth \
            || echo "WARN: SIM checkpoint download failed — fetch it manually into scoring/checkpoints/ (UniSpeech README)."
    fi
fi

# --- psutil in every venv (for bench memory tracking) ---
# Bench reports include peak CPU RSS via psutil. The runner falls back to
# `None` if psutil is missing, so this is best-effort — but cheap to install.
echo; cyan "=== psutil in every venv (for bench memory tracking) ==="
for v in venvs/*/bin/python; do
    want "$(basename "$(dirname "$(dirname "$v")")")" || continue
    if [ -x "$v" ]; then
        uv pip install --python "$v" psutil --quiet >/dev/null 2>&1 || true
    fi
done
green "psutil: ensured in all venvs"

# --- NAQ deps in every venv (librosa + scipy for naq scoring) ---
echo; cyan "=== NAQ deps in every venv (librosa + scipy for naq scoring) ==="
# Pure-acoustic NAQ; librosa + scipy are all that's needed. A learned
# MOS predictor was considered and dropped — install portability across
# heterogeneous venvs wasn't workable.
for v in venvs/*/bin/python; do
    want "$(basename "$(dirname "$(dirname "$v")")")" || continue
    if [ -x "$v" ]; then
        uv pip install --python "$v" librosa scipy --quiet >/dev/null 2>&1 || true
    fi
done
green "naq deps: ensured in all venvs"

echo
green "Done. Run: python bench.py"
