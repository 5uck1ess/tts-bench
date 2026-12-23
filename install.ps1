# Install model venvs (one per model, isolated dependency trees). Idempotent.
#
# Uses `uv pip install --python <venv-python>` rather than `python -m pip` because
# `uv venv` doesn't seed pip into the venv by default. uv's pip is also much faster.

# Optional model filter: .\install.ps1 kokoro,miso installs ONLY the named stanzas.
# Slugs are the venvs\<slug> dir names; `scoring` selects the objective-metrics venv.
# No args = install everything. bench.py skips models whose venv is absent, so a
# partial install benches fine.
param([string[]]$Models = @())

Set-Location $PSScriptRoot

function Want([string]$Slug) {
    if ($Models.Count -eq 0) { return $true }
    return [bool]($Models -contains $Slug)
}

function Step($name) { Write-Host "`n=== $name ===" -ForegroundColor Cyan }

function Invoke-Checked {
    param([string]$Description, [scriptblock]$Script)
    & $Script
    if ($LASTEXITCODE -ne 0) {
        Write-Host "FAILED: $Description (exit $LASTEXITCODE)" -ForegroundColor Red
        throw "$Description failed"
    }
}

Step "Pocket-TTS"
if (-not (Want "pocket")) { Write-Host "pocket: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not ((Test-Path "venvs\pocket\Scripts\python.exe") -and $(& "venvs\pocket\Scripts\python.exe" -c "import importlib.resources as r, pocket_tts; assert 'db04f0e653473e5c7333c69686ac92b7460b0c1d' in (r.files('pocket_tts') / 'config' / 'english_18m_2026-10.yaml').read_text(encoding='utf-8')" 2>$null; $LASTEXITCODE -eq 0))) {
    if (-not (Test-Path "venvs\pocket\Scripts\python.exe")) { Invoke-Checked "uv venv pocket" { uv venv venvs\pocket --python 3.11 } }
    if (-not (Test-Path "venvs\pocket\src")) {
        # Pinned: an unpinned clone silently drifted the live row from v2.1.0 to
        # whatever HEAD was on install day. v3.1.0 sets default_temperature 0.3
        # (v2.1.0 fell back to 0.7); v4.0.0 re-points `english` to a new checkpoint
        # and retrains fr/es; v4.0.1 fixes sub-20m models (english_18m_2026-10
        # @db04f0e6) and Windows UTF-8 config loading without changing english_2026-09_2/fr/es.
        Invoke-Checked "git clone pocket-tts" { git clone --branch v4.0.1 --depth 1 https://github.com/kyutai-labs/pocket-tts venvs\pocket\src }
    } else {
        Invoke-Checked "git fetch pocket-tts v4.0.1" { git -C venvs\pocket\src fetch --depth 1 origin tag v4.0.1 }
        Invoke-Checked "git checkout pocket-tts v4.0.1" { git -C venvs\pocket\src checkout v4.0.1 }
    }
    Invoke-Checked "uv pip install pocket-tts" { uv pip install --python venvs\pocket\Scripts\python.exe -e venvs\pocket\src }
    Invoke-Checked "uv pip install pocket deps" { uv pip install --python venvs\pocket\Scripts\python.exe soundfile numpy }
    Write-Host "pocket: ok" -ForegroundColor Green
} else {
    Write-Host "pocket: already installed" -ForegroundColor Gray
}

Step "VelvetVoice (Pocket-TTS 18M/7M runtime + LavaSR v2 48kHz)"
if (-not (Want "velvet")) { Write-Host "velvet: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not ((Test-Path "venvs\velvet\Scripts\python.exe") -and $(& "venvs\velvet\Scripts\python.exe" -c "import velvet_tts, vocos, soundfile, torch, torchaudio; from torchaudio.transforms import Resample; assert torch.version.cuda" 2>$null; $LASTEXITCODE -eq 0))) {
    # Gate on imports (incl. cu128 torch + torchaudio Resample), not just python.exe.
    if (-not (Test-Path "venvs\velvet\Scripts\python.exe")) { Invoke-Checked "uv venv velvet" { uv venv venvs\velvet --python 3.12 } }
    Invoke-Checked "uv pip install velvet_tts" { uv pip install --python venvs\velvet\Scripts\python.exe "velvet_tts @ git+https://github.com/ysharma3501/VelvetVoice.git@5207936520146cd2501cfb238fc994652a57f8fc" soundfile numpy }
    # cu128 torch + torchaudio LAST (Blackwell sm_120); PyPI torch on Windows is CPU-only.
    Invoke-Checked "torch cu128 for velvet" { uv pip install --python venvs\velvet\Scripts\python.exe --reinstall torch torchaudio --index-url https://download.pytorch.org/whl/cu128 }
    Write-Host "velvet: ok (Pocket-TTS 18M/7M + LavaSR v2 48kHz, weights auto-download from HF on first use)" -ForegroundColor Green
} else {
    Write-Host "velvet: already installed" -ForegroundColor Gray
}

Step "VoXtream3 (full-stream multilingual zero-shot cloner, 24kHz Mimi, CUDA + CPU GGUF)"
if (-not (Want "voxtream")) { Write-Host "voxtream: skipped (not in install filter)" -ForegroundColor DarkGray
} else {
    $vtRedimnetCommit = "c5bbe0b76e37df698c403f8844e41304ceab6307"
    $vtInstalled = (Test-Path "venvs\voxtream\Scripts\python.exe") `
        -and (Test-Path "venvs\voxtream\espeak-ng\espeak-ng.exe") `
        -and (Test-Path "venvs\voxtream\redimnet2\redimnet2\redimnet2.py") `
        -and ((& git -C "venvs\voxtream\redimnet2" rev-parse HEAD 2>$null) -eq $vtRedimnetCommit) `
        -and $(& "venvs\voxtream\Scripts\python.exe" -c "import importlib.metadata as m, voxtream, torch, torchaudio, llama_cpp, soundfile, espeakng_loader; assert m.version('voxtream') == '0.3.0' and torch.version.cuda" 2>$null; $LASTEXITCODE -eq 0)
    if (-not $vtInstalled) {
        # Python 3.12 required (renikud-onnx>=0.1.1 fails resolution on 3.11).
        if (-not (Test-Path "venvs\voxtream\Scripts\python.exe")) { Invoke-Checked "uv venv voxtream" { uv venv venvs\voxtream --python 3.12 } }
        # Prebuilt llama-cpp-python CPU wheel avoids Windows MinGW sdist compile failures;
        # cu128 torch + torchaudio installed LAST (Blackwell sm_120).
        Invoke-Checked "uv pip install voxtream" { uv pip install --python venvs\voxtream\Scripts\python.exe "https://github.com/abetlen/llama-cpp-python/releases/download/v0.3.38/llama_cpp_python-0.3.38-py3-none-win_amd64.whl" "voxtream==0.3.0" psutil }
        Invoke-Checked "torch cu128 for voxtream" { uv pip install --python venvs\voxtream\Scripts\python.exe --reinstall-package torch --reinstall-package torchaudio torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128 }
        if (-not (Test-Path "venvs\voxtream\redimnet2\.git")) {
            if (Test-Path "venvs\voxtream\redimnet2") { Remove-Item -Recurse -Force "venvs\voxtream\redimnet2" }
            Invoke-Checked "git clone redimnet2" { git clone -q https://github.com/PalabraAI/redimnet2 venvs\voxtream\redimnet2 }
        }
        if ((& git -C "venvs\voxtream\redimnet2" rev-parse HEAD 2>$null) -ne $vtRedimnetCommit) {
            Invoke-Checked "git fetch redimnet2" { git -C venvs\voxtream\redimnet2 fetch -q origin }
            Invoke-Checked "git checkout redimnet2" { git -C venvs\voxtream\redimnet2 checkout -q $vtRedimnetCommit }
        }
        if (-not (Test-Path "venvs\voxtream\espeak-ng\espeak-ng.exe")) {
            # voxtream's English ESpeak phonemizer shells out to `espeak-ng --version` at import time.
            # Admin-extract the official MSI into venvs\voxtream\espeak-ng (no system install, no UAC).
            # Always fetch a fresh MSI and clean up on exit so a partial download never blocks retries.
            $msi = Join-Path $env:TEMP "espeak-ng-1.52.0-voxtream.msi"
            $stage = Join-Path $env:TEMP "espeak-ng-extract-voxtream"
            try {
                Remove-Item -Force $msi -ErrorAction SilentlyContinue
                Remove-Item -Recurse -Force $stage -ErrorAction SilentlyContinue
                try {
                    Invoke-WebRequest "https://github.com/espeak-ng/espeak-ng/releases/download/1.52.0/espeak-ng.msi" -OutFile $msi -ErrorAction Stop
                } catch {
                    Write-Host "FAILED: download espeak-ng msi ($($_.Exception.Message))" -ForegroundColor Red
                    throw
                }
                if (-not (Test-Path $msi)) {
                    Write-Host "FAILED: espeak-ng msi missing after download" -ForegroundColor Red
                    throw "espeak-ng msi missing after download"
                }
                $msiProc = Start-Process msiexec -ArgumentList "/a `"$msi`" /qn TARGETDIR=`"$stage`"" -Wait -PassThru
                if ($null -eq $msiProc -or $msiProc.ExitCode -ne 0) {
                    $code = if ($msiProc) { $msiProc.ExitCode } else { "unknown" }
                    Write-Host "FAILED: extract espeak-ng msi (exit $code)" -ForegroundColor Red
                    throw "extract espeak-ng msi failed (exit $code)"
                }
                $extracted = Join-Path $stage "eSpeak NG"
                if (-not (Test-Path (Join-Path $extracted "espeak-ng.exe"))) {
                    Write-Host "FAILED: portable espeak-ng extraction missing espeak-ng.exe" -ForegroundColor Red
                    throw "portable espeak-ng extraction missing espeak-ng.exe"
                }
                if (Test-Path "venvs\voxtream\espeak-ng") { Remove-Item -Recurse -Force "venvs\voxtream\espeak-ng" }
                Move-Item $extracted "venvs\voxtream\espeak-ng" -ErrorAction Stop
            } finally {
                Remove-Item -Force $msi -ErrorAction SilentlyContinue
                Remove-Item -Recurse -Force $stage -ErrorAction SilentlyContinue
            }
        }
        if (-not (Test-Path "venvs\voxtream\espeak-ng\espeak-ng.exe")) {
            Write-Host "FAILED: venvs\voxtream\espeak-ng\espeak-ng.exe missing after install" -ForegroundColor Red
            throw "voxtream portable espeak-ng missing"
        }
        if ((-not (Test-Path "venvs\voxtream\redimnet2\redimnet2\redimnet2.py")) -or ((& git -C "venvs\voxtream\redimnet2" rev-parse HEAD 2>$null) -ne $vtRedimnetCommit)) {
            Write-Host "FAILED: venvs\voxtream\redimnet2 missing or not at commit $vtRedimnetCommit" -ForegroundColor Red
            throw "voxtream redimnet2 pin check failed"
        }
        Invoke-Checked "verify voxtream install" { & "venvs\voxtream\Scripts\python.exe" -c "import importlib.metadata as m, voxtream, torch, torchaudio, llama_cpp, soundfile, espeakng_loader; assert m.version('voxtream') == '0.3.0' and torch.version.cuda" }
        Write-Host "voxtream: ok (herimor/voxtream3 + Mimi + ReDimNet2 weights auto-download on first use)" -ForegroundColor Green
    } else {
        Write-Host "voxtream: already installed" -ForegroundColor Gray
    }
}

Step "NeuTTS (Air + Nano share this venv)"
if (-not (Want "neutts")) { Write-Host "neutts: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\neutts\Scripts\python.exe")) {
    Invoke-Checked "uv venv neutts" { uv venv venvs\neutts --python 3.11 }
    # Pinned: 2.0.0 drops torch and the codec from the base install, which breaks Air/Nano.
    & uv pip install --python venvs\neutts\Scripts\python.exe "neutts==1.2.1"
    if ($LASTEXITCODE -ne 0) {
        Write-Host "PyPI install failed, cloning from GitHub..." -ForegroundColor Yellow
        if (-not (Test-Path "venvs\neutts\src")) {
            Invoke-Checked "git clone neutts" { git clone https://github.com/neuphonic/neutts venvs\neutts\src }
        }
        Invoke-Checked "uv pip install neutts source" { uv pip install --python venvs\neutts\Scripts\python.exe -e venvs\neutts\src }
    }
    Invoke-Checked "uv pip install neutts deps" { uv pip install --python venvs\neutts\Scripts\python.exe torch soundfile numpy llama-cpp-python }
    Write-Host "neutts: ok" -ForegroundColor Green
} else {
    Write-Host "neutts: already installed" -ForegroundColor Gray
}

Step "NeuTTS Mini 1 (native CPU engine, no torch)"
if (-not (Want "neutts_mini")) { Write-Host "neutts_mini: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\neutts_mini\Scripts\python.exe")) {
    # Separate from venvs\neutts: 2.x has the Mini engine but moves Air/Nano's torch deps to an extra.
    Invoke-Checked "uv venv neutts_mini" { uv venv venvs\neutts_mini --python 3.11 }
    Invoke-Checked "uv pip install neutts_mini" { uv pip install --python venvs\neutts_mini\Scripts\python.exe "neutts==2.0.0" soundfile numpy psutil }
    Write-Host "neutts_mini: ok (gated weights: accept the terms at huggingface.co/neuphonic/neutts-mini-1, then hf auth login)" -ForegroundColor Green
} else {
    Write-Host "neutts_mini: already installed" -ForegroundColor Gray
}

Step "LuxTTS"
if (-not (Want "luxtts")) { Write-Host "luxtts: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\luxtts\Scripts\python.exe")) {
    Invoke-Checked "uv venv luxtts" { uv venv venvs\luxtts --python 3.11 }
    & uv pip install --python venvs\luxtts\Scripts\python.exe luxtts
    if ($LASTEXITCODE -ne 0) {
        Write-Host "PyPI install failed, cloning from GitHub..." -ForegroundColor Yellow
        if (-not (Test-Path "venvs\luxtts\src")) {
            Invoke-Checked "git clone LuxTTS" { git clone https://github.com/ysharma3501/LuxTTS venvs\luxtts\src }
        }
        Invoke-Checked "uv pip install luxtts source" { uv pip install --python venvs\luxtts\Scripts\python.exe -e venvs\luxtts\src }
    }
    Invoke-Checked "uv pip install luxtts deps" { uv pip install --python venvs\luxtts\Scripts\python.exe torch soundfile numpy }
    Write-Host "luxtts: ok" -ForegroundColor Green
} else {
    Write-Host "luxtts: already installed" -ForegroundColor Gray
}

Step "Kokoro-82M"
if (-not (Want "kokoro")) { Write-Host "kokoro: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\kokoro\Scripts\python.exe")) {
    Invoke-Checked "uv venv kokoro" { uv venv venvs\kokoro --python 3.11 }
    Invoke-Checked "uv pip install kokoro" { uv pip install --python venvs\kokoro\Scripts\python.exe kokoro soundfile numpy }
    # misaki (Kokoro's tokenizer) auto-downloads spaCy en_core_web_sm via spacy.cli.download()
    # which shells out to pip. uv venvs have no pip, so pre-install the model wheel directly.
    Invoke-Checked "spacy en_core_web_sm" {
        uv pip install --python venvs\kokoro\Scripts\python.exe `
            https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
    }
    Write-Host "kokoro: ok" -ForegroundColor Green
} else {
    Write-Host "kokoro: already installed" -ForegroundColor Gray
}

Step "KittenTTS"
if (-not (Want "kittentts")) { Write-Host "kittentts: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\kittentts\Scripts\python.exe")) {
    Invoke-Checked "uv venv kittentts" { uv venv venvs\kittentts --python 3.11 }
    # KittenTTS uses phonemizer + espeak-ng. espeakng-loader bundles the DLL.
    Invoke-Checked "uv pip install kittentts" { uv pip install --python venvs\kittentts\Scripts\python.exe kittentts espeakng-loader soundfile numpy }
    Write-Host "kittentts: ok" -ForegroundColor Green
} else {
    Write-Host "kittentts: already installed" -ForegroundColor Gray
}

Step "KittenTTS Nano 0.8 (own venv; same `kittentts` package name as Nano 0.1)"
if (-not (Want "kittentts08")) { Write-Host "kittentts08: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\kittentts08\Scripts\python.exe")) {
    Invoke-Checked "uv venv kittentts08" { uv venv venvs\kittentts08 --python 3.11 }
    # Nano 0.8 ships as a GitHub release wheel; PyPI `kittentts` stops at 0.1.3.
    Invoke-Checked "uv pip install kittentts 0.8.1" { uv pip install --python venvs\kittentts08\Scripts\python.exe "kittentts @ https://github.com/KittenML/KittenTTS/releases/download/0.8.1/kittentts-0.8.1-py3-none-any.whl" espeakng-loader soundfile numpy psutil }
    Write-Host "kittentts08: ok" -ForegroundColor Green
} else {
    Write-Host "kittentts08: already installed" -ForegroundColor Gray
}

Step "KittenTTS 2 (kittenml, torch engine; cpu + cuda, presets + cloning)"
if (-not (Want "kittentts2")) { Write-Host "kittentts2: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\kittentts2\Scripts\python.exe")) {
    Invoke-Checked "uv venv kittentts2" { uv venv venvs\kittentts2 --python 3.11 }
    Invoke-Checked "uv pip install kittenml" { uv pip install --python venvs\kittentts2\Scripts\python.exe "kittenml==0.9.6" "transformers==5.20.2" psutil }
    # cu128 wheels for Blackwell (RTX 5090, sm_120), LAST: kittenml pulls PyPI's CPU torch.
    Invoke-Checked "torch cu128 for kittentts2" { uv pip install --python venvs\kittentts2\Scripts\python.exe --reinstall-package torch --reinstall-package torchaudio torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128 }
    Write-Host "kittentts2: ok" -ForegroundColor Green
} else {
    Write-Host "kittentts2: already installed" -ForegroundColor Gray
}

Step "KittenTTS 2 C++ (kitten_tts_cpp, llama.cpp fork; CPU-only, presets only)"
if (-not (Want "kittentts2_cpp")) { Write-Host "kittentts2_cpp: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\kittentts2_cpp\Scripts\python.exe")) {
    Invoke-Checked "uv venv kittentts2_cpp" { uv venv venvs\kittentts2_cpp --python 3.11 }
    # Prebuilt win_amd64 wheel; it pins torch==2.13.0 (CPU LibTorch for the decoder).
    Invoke-Checked "uv pip install kitten_tts_cpp" { uv pip install --python venvs\kittentts2_cpp\Scripts\python.exe "kitten_tts_cpp==0.2.0" psutil }
    Write-Host "kittentts2_cpp: ok" -ForegroundColor Green
} else {
    Write-Host "kittentts2_cpp: already installed" -ForegroundColor Gray
}

Step "Piper"
if (-not (Want "piper")) { Write-Host "piper: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\piper\Scripts\python.exe")) {
    Invoke-Checked "uv venv piper" { uv venv venvs\piper --python 3.11 }
    # piper-tts 1.4+ bundles espeak-ng, no piper-phonemize dependency, Windows-clean.
    Invoke-Checked "uv pip install piper" { uv pip install --python venvs\piper\Scripts\python.exe piper-tts soundfile numpy }
    Write-Host "piper: ok (voices auto-download on first use to ~/.cache/piper-voices)" -ForegroundColor Green
} else {
    Write-Host "piper: already installed" -ForegroundColor Gray
}

Step "sanoTTS"
if (-not (Want "sanotts")) { Write-Host "sanotts: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\sanotts\Scripts\python.exe")) {
    Invoke-Checked "uv venv sanotts" { uv venv venvs\sanotts --python 3.11 }
    # Voice packs download on first use into ~/.cache/sanotts/.
    Invoke-Checked "uv pip install sanotts" { uv pip install --python venvs\sanotts\Scripts\python.exe "sanotts[espeak]==0.5.0" soundfile numpy psutil }
    Write-Host "sanotts: ok" -ForegroundColor Green
} else {
    Write-Host "sanotts: already installed" -ForegroundColor Gray
}

Step "Flock Speech 0.2.3 (Junco + Goldfinch; ONNX Runtime CPU, no torch; weights bundled in the wheel)"
if (-not (Want "flockspeech")) { Write-Host "flockspeech: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\flockspeech\Scripts\python.exe")) {
    Invoke-Checked "uv venv flockspeech" { uv venv venvs\flockspeech --python 3.11 }
    Invoke-Checked "uv pip install flockspeech" { uv pip install --python venvs\flockspeech\Scripts\python.exe "flockspeech==0.2.3" soundfile psutil }
    Write-Host "flockspeech: ok" -ForegroundColor Green
} else {
    Write-Host "flockspeech: already installed" -ForegroundColor Gray
}

Step "Paradee-8M v1.3 + PiVo-1.4M (ONNX Runtime CPU, no torch)"
if (-not (Want "paradee")) { Write-Host "paradee: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\paradee\Scripts\python.exe")) {
    # misaki 0.9.x needs Python < 3.13. en_core_web_sm is installed up front because misaki
    # otherwise pip-downloads it at first use, and uv venvs have no pip. Weights: HF tag v1.3.
    Invoke-Checked "uv venv paradee" { uv venv venvs\paradee --python 3.11 }
    Invoke-Checked "uv pip install paradee" { uv pip install --python venvs\paradee\Scripts\python.exe "paradee @ git+https://github.com/sahilmahendrakar/paradee@af5ca1a17daad860d1aea60510d93d8dbd1d7b6f" "en_core_web_sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl" soundfile psutil }
    Write-Host "paradee: ok" -ForegroundColor Green
} else {
    Write-Host "paradee: already installed" -ForegroundColor Gray
}
if (-not (Want "pivo")) { Write-Host "pivo: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\pivo\Scripts\python.exe")) {
    # No pip package: runners/pivo_runner.py snapshot-downloads the HF repo at a pinned
    # revision and imports its bundled pivo/ code.
    Invoke-Checked "uv venv pivo" { uv venv venvs\pivo --python 3.11 }
    Invoke-Checked "uv pip install pivo deps" { uv pip install --python venvs\pivo\Scripts\python.exe "numpy>=1.26,<3" "onnxruntime>=1.20,<2" soundfile psutil "huggingface-hub>=0.36" }
    Write-Host "pivo: ok" -ForegroundColor Green
} else {
    Write-Host "pivo: already installed" -ForegroundColor Gray
}

Step "Chotu-TTS v0.3 (ONNX Runtime CPU, no torch)"
if (-not (Want "chotu")) { Write-Host "chotu: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\chotu\Scripts\python.exe")) {
    # misaki 0.9.x needs Python < 3.13. Install core misaki + trf=False EN deps explicitly
    # instead of misaki[en] (which pulls spacy-curated-transformers -> torch).
    # en_core_web_sm is installed up front because uv venvs have no pip.
    Invoke-Checked "uv venv chotu" { uv venv venvs\chotu --python 3.11 }
    Invoke-Checked "uv pip install chotu deps" {
        uv pip install --python venvs\chotu\Scripts\python.exe `
            "numpy>=1.26,<3" "onnxruntime>=1.20,<2" "misaki>=0.9.4,<1" "spacy>=3.7" `
            "num2words>=0.5.14" "phonemizer-fork>=3.3" "espeakng-loader>=0.2.4" `
            "en_core_web_sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl" `
            soundfile psutil "huggingface-hub>=0.36"
    }
    Write-Host "chotu: ok" -ForegroundColor Green
} else {
    Write-Host "chotu: already installed" -ForegroundColor Gray
}

Step "Scylla's Band"
if (-not (Want "scyllasband")) { Write-Host "scyllasband: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\scyllasband\Scripts\python.exe")) {
    Invoke-Checked "uv venv scyllasband" { uv venv venvs\scyllasband --python 3.11 }
    Invoke-Checked "git clone scyllasband" { git clone --depth 1 https://github.com/lowkeytea/scyllasband venvs\scyllasband\src }
    Invoke-Checked "uv pip install scyllasband" { uv pip install --python venvs\scyllasband\Scripts\python.exe -e venvs\scyllasband\src soundfile }
    Invoke-Checked "download scyllasband bundle" {
        Push-Location venvs\scyllasband\src
        try { & "..\Scripts\python.exe" -m scyllasband download --flavor litert --yes } finally { Pop-Location }
    }
    Write-Host "scyllasband: ok" -ForegroundColor Green
} else {
    Write-Host "scyllasband: already installed" -ForegroundColor Gray
}

Step "Inflect v2 (Nano 3.96M + Micro 9.36M share this venv)"
if (-not (Want "inflect")) { Write-Host "inflect: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\inflect\Scripts\python.exe")) {
    Invoke-Checked "uv venv inflect" { uv venv venvs\inflect --python 3.11 }
    # Deps mirror the model repos' requirements.txt (minus torch, installed below).
    # phonemizer + espeakng-loader is the same frontend stack KittenTTS uses.
    Invoke-Checked "uv pip install inflect deps" { uv pip install --python venvs\inflect\Scripts\python.exe "huggingface-hub>=0.36" "numpy>=1.26,<3" "scipy>=1.13" "soundfile>=0.13" "phonemizer>=3.3" "espeakng-loader>=0.2.4" "num2words>=0.5.14" "Unidecode>=1.3.8" psutil }
    # cu128 wheels for Blackwell (RTX 5090, sm_120). PyPI's Windows torch is CPU-only.
    Invoke-Checked "torch cu128 for inflect" { uv pip install --python venvs\inflect\Scripts\python.exe torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128 }
    # Not a PyPI package — each HF repo ships its own inference.py + runtime/.
    # Pinned to the 2.1.0 release SHAs (the project is young and still patching).
    # ~54 MB of weights total; evaluation/samples/docs/onnx are skipped.
    Invoke-Checked "download inflect weights" { & "venvs\inflect\Scripts\python.exe" -c "from huggingface_hub import snapshot_download as d; [d(r, revision=v, local_dir=p, ignore_patterns=['evaluation/*','samples/*','assets/*','docs/*','onnx/*']) for r,v,p in [('owensong/Inflect-Nano-v2','e9993b04695c836ce221fb9614cc011523399f7e','venvs/inflect/src/Inflect-Nano-v2'),('owensong/Inflect-Micro-v2','132edf8700da8e0d3fa81cdc0fd8844926fc6582','venvs/inflect/src/Inflect-Micro-v2')]]" }
    Write-Host "inflect: ok" -ForegroundColor Green
} else {
    Write-Host "inflect: already installed" -ForegroundColor Gray
}

Step "AuroraTTS-100K (95.6K params, transformers remote code)"
if (-not (Want "auroratts")) { Write-Host "auroratts: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\auroratts\Scripts\python.exe")) {
    Invoke-Checked "uv venv auroratts" { uv venv venvs\auroratts --python 3.11 }
    # transformers pinned: the checkpoint ships trust_remote_code modeling code, and the
    # runner pins its revision. NLTK corpora for g2p_en download on first use.
    Invoke-Checked "uv pip install auroratts deps" { uv pip install --python venvs\auroratts\Scripts\python.exe "transformers==4.57.1" safetensors huggingface-hub g2p_en nltk numpy soundfile psutil }
    # cu128 wheels for Blackwell (RTX 5090, sm_120), LAST. PyPI's Windows torch is CPU-only.
    Invoke-Checked "torch cu128 for auroratts" { uv pip install --python venvs\auroratts\Scripts\python.exe torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128 }
    Write-Host "auroratts: ok" -ForegroundColor Green
} else {
    Write-Host "auroratts: already installed" -ForegroundColor Gray
}

Step "Hojo-TTS-Light (40M preset + 80M cloner share this venv; ONNX Runtime, no torch)"
if (-not (Want "hojo")) { Write-Host "hojo: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\hojo\Scripts\python.exe")) {
    Invoke-Checked "uv venv hojo" { uv venv venvs\hojo --python 3.12 }
    # Not a package: each size ships its own onnx_model.py; the runner imports from src.
    if (-not (Test-Path "venvs\hojo\src")) {
        Invoke-Checked "git clone hojo" { git clone https://github.com/HojoAI/Hojo-TTS-Light venvs\hojo\src }
        Invoke-Checked "pin hojo" { git -C venvs\hojo\src checkout -q 7b2c674b0b02a979670a9496c9ed471ff99c05cf }
    }
    # WeTextProcessing is left out: it needs pynini (no Windows build) and the runner skips TN.
    # onnxruntime-gpu 1.21.1 per upstream (1.25 breaks the 80M decoder on CUDA); it also runs CPU.
    # The nvidia-* wheels supply CUDA 12 + cuDNN 9; the runner puts their bin dirs on PATH.
    Invoke-Checked "uv pip install hojo deps" { uv pip install --python venvs\hojo\Scripts\python.exe "numpy>=1.26.4,<2" scipy librosa soundfile tokenizers onnx "onnxruntime-gpu==1.21.1" huggingface_hub psutil "nvidia-cudnn-cu12==9.*" "nvidia-cuda-runtime-cu12==12.*" "nvidia-cublas-cu12==12.*" "nvidia-cufft-cu12==11.*" "nvidia-curand-cu12==10.*" "nvidia-cuda-nvrtc-cu12==12.*" }
    Invoke-Checked "download hojo weights" { & "venvs\hojo\Scripts\python.exe" -c "from huggingface_hub import snapshot_download as d; [d(r, revision=v, local_dir=p) for r,v,p in [('HojoAI/Hojo-TTS-Light-40M','c3cf21c77dc04b220aa4dabe20fc59e66a2a5485','venvs/hojo/models-40m'),('HojoAI/Hojo-TTS-Light','d9c02af95496b6363b44944326d71491ab8905b0','venvs/hojo/models-80m')]]" }
    Write-Host "hojo: ok" -ForegroundColor Green
} else {
    Write-Host "hojo: already installed" -ForegroundColor Gray
}

Step "Phonon (Gradium ptts wheel, Rust runtime, no torch; phonon_31m + phonon_40m share this venv; 40m repos are gated — accept terms on HF)"
if (-not (Want "ptts")) { Write-Host "ptts: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\ptts\Scripts\python.exe")) {
    Invoke-Checked "uv venv ptts" { uv venv venvs\ptts --python 3.11 }
    # CPU-only wheel (CUDA/Vulkan are from-source Cargo features). Checkpoints are
    # pinned by revision in runners/phonon_runner.py and download on first load.
    Invoke-Checked "uv pip install ptts" { uv pip install --python venvs\ptts\Scripts\python.exe "ptts==0.7.1" "huggingface-hub>=0.36" numpy soundfile psutil }
    Write-Host "ptts: ok" -ForegroundColor Green
} elseif ((& venvs\ptts\Scripts\python.exe -c "import ptts; print(ptts.__version__)" 2>$null) -ne "0.7.1") {
    # A venv from an older pin would otherwise be kept and bench the new checkpoints on the old runtime.
    Invoke-Checked "uv pip install ptts (upgrade to pin)" { uv pip install --python venvs\ptts\Scripts\python.exe "ptts==0.7.1" }
    Write-Host "ptts: upgraded to 0.7.1" -ForegroundColor Green
} else {
    Write-Host "ptts: already installed (0.7.1)" -ForegroundColor Gray
}

Step "LinnetTTS (VoxRT Rust runtime, no torch; wheel built from pinned source — needs rustup + MSVC Build Tools)"
if (-not (Want "linnet")) { Write-Host "linnet: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\linnet\Scripts\python.exe")) {
    # PyPI linnet-tts 0.1.1 has no Windows wheel and no sdist, so build the abi3 wheel from
    # the same commit with maturin (~15 s). Weights are pinned in runners/linnet_runner.py.
    $cargo = "$env:USERPROFILE\.cargo\bin"
    if (-not (Test-Path "$cargo\cargo.exe")) { throw "linnet: install Rust first (rustup-init.exe -y --profile minimal)" }
    $env:PATH = "$cargo;$env:PATH"
    $src = Join-Path $env:TEMP "linnet-src"
    if (Test-Path $src) { Remove-Item -Recurse -Force $src }
    New-Item -ItemType Directory -Force $src | Out-Null
    # A cmdlet, not a native exe: it never sets $LASTEXITCODE, so Invoke-Checked would read a
    # stale value. -ErrorAction Stop makes a failed download throw instead.
    Invoke-WebRequest "https://codeload.github.com/VoxRT/LinnetTTS/tar.gz/5ddd09c03464d2236f5e59b9695a63a38ba306af" -OutFile "$src.tar.gz" -ErrorAction Stop
    Invoke-Checked "extract linnet source" { tar -xzf "$src.tar.gz" -C $src }
    Invoke-Checked "uv venv linnet" { uv venv venvs\linnet --python 3.11 }
    Invoke-Checked "uv pip install linnet deps" { uv pip install --python venvs\linnet\Scripts\python.exe maturin numpy soundfile psutil "huggingface-hub>=0.36" }
    $bind = Join-Path (Get-ChildItem $src -Directory)[0].FullName "bindings\python"
    Invoke-Checked "maturin build linnet" { & venvs\linnet\Scripts\maturin.exe build --release --interpreter venvs\linnet\Scripts\python.exe -m "$bind\Cargo.toml" }
    $whl = (Get-ChildItem -Recurse $src -Filter "linnet_tts-*.whl")[0].FullName
    Invoke-Checked "uv pip install linnet wheel" { uv pip install --python venvs\linnet\Scripts\python.exe $whl }
    Write-Host "linnet: ok" -ForegroundColor Green
} else {
    Write-Host "linnet: already installed" -ForegroundColor Gray
}

Step "ribt (Rust + tang IR, no torch; CLI built with cargo -- needs rustup + WinLibs GCC for the cpu backend)"
if (-not (Want "ribt")) { Write-Host "ribt: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\ribt\target-cpu\release\ribt-tts.exe")) {
    # No Python package: runners/ribt_runner.py drives the ribt-tts CLI. The cpu backend
    # compiles its kernels at load with a gcc-style cc (-shared -fPIC); MSVC cl can't, so
    # install WinLibs GCC (the runner finds it under WinGet\Packages, or set RIBT_CC).
    $cargo = "$env:USERPROFILE\.cargo\bin"
    if (-not (Test-Path "$cargo\cargo.exe")) { throw "ribt: install Rust first (rustup-init.exe -y --profile minimal)" }
    $env:PATH = "$cargo;$env:PATH"
    if (-not (Get-ChildItem "$env:LOCALAPPDATA\Microsoft\WinGet\Packages" -Directory -Filter "BrechtSanders.WinLibs*" -ErrorAction SilentlyContinue)) {
        Invoke-Checked "winget WinLibs GCC" { winget install -e --id BrechtSanders.WinLibs.POSIX.UCRT --accept-package-agreements --accept-source-agreements --disable-interactivity }
    }
    Invoke-Checked "uv venv ribt" { uv venv venvs\ribt --python 3.11 --allow-existing }
    Invoke-Checked "uv pip install ribt deps" { uv pip install --python venvs\ribt\Scripts\python.exe numpy soundfile scipy psutil "huggingface-hub>=0.36" }
    if (-not (Test-Path "venvs\ribt\src")) { Invoke-Checked "clone ribt" { git clone -q https://github.com/muni-works/ribt venvs\ribt\src } }
    Invoke-Checked "checkout ribt" { git -C venvs\ribt\src checkout -q e729c299bd095817577a47b4bb004361ac1d1843 }
    Push-Location venvs\ribt\src
    try {
        Invoke-Checked "cargo build ribt cpu" { cargo build --release --no-default-features --features cpu --target-dir ..\target-cpu }
        Invoke-Checked "cargo build ribt cuda" { cargo build --release --no-default-features --features cuda --target-dir ..\target-cuda }
    } finally { Pop-Location }
    Invoke-Checked "download ribt weights" { & "venvs\ribt\Scripts\python.exe" -c "from huggingface_hub import snapshot_download as d; d('municipal-robotics/ribt', revision='901d7cf930f4d24261d0e5a97c1697158be59571', local_dir='venvs/ribt/weights')" }
    Write-Host "ribt: ok" -ForegroundColor Green
} else {
    Write-Host "ribt: already installed" -ForegroundColor Gray
}

Step "ZONOS3-Mini (Zyphra C++/ggml runtime, no torch; built with VS 2022 Build Tools + CUDA 13 toolkit)"
# "Installed" = the completion marker written after EVERY step (cpu + cuda build + weights)
# succeeded, AND a cuda build exists whenever a CUDA 13 toolkit is present -- so a failed
# weights download, or a toolkit installed later, re-runs the stanza (all steps idempotent).
$z3nvcc = Get-ChildItem "$env:ProgramFiles\NVIDIA GPU Computing Toolkit\CUDA\v13*\bin\nvcc.exe" -ErrorAction SilentlyContinue | Select-Object -Last 1
$z3done = (Test-Path "venvs\zonos3\.install-complete") -and ((-not $z3nvcc) -or (Test-Path "venvs\zonos3\bin-cuda\zonos3-server.exe"))
if (-not (Want "zonos3_mini")) { Write-Host "zonos3_mini: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not $z3done) {
    Remove-Item -Force "venvs\zonos3\.install-complete" -ErrorAction SilentlyContinue
    # runners/zonos3_mini_runner.py drives zonos3-server (one per bench cell). Upstream's
    # Python runtime (servers/sgl) is Linux/CUDA-only, so Windows builds servers/ggml.
    # patches/zonos3_mini_ggml.patch: MSVC build fix + a ZONOS3_THREADS override (see runner).
    # The CUDA build needs a FULL toolkit (nvcc); on this rig only v13.0 has one (12.8/12.9
    # are headers only), and the VS CUDA integration is absent, so build with Ninja + vcvars.
    $vcvars = Get-ChildItem "${env:ProgramFiles(x86)}\Microsoft Visual Studio\2022\*\VC\Auxiliary\Build\vcvars64.bat" -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $vcvars) { throw "zonos3_mini: needs Visual Studio 2022 Build Tools (C++ workload)" }
    Invoke-Checked "uv venv zonos3" { uv venv venvs\zonos3 --python 3.12 --allow-existing }
    Invoke-Checked "uv pip install zonos3 deps" { uv pip install --python venvs\zonos3\Scripts\python.exe numpy soundfile psutil "huggingface-hub>=0.36" }
    if (-not (Test-Path "venvs\zonos3\src")) { Invoke-Checked "clone zonos3" { git clone -q https://github.com/Zyphra/ZONOS3-Mini venvs\zonos3\src } }
    Invoke-Checked "checkout zonos3" { git -C venvs\zonos3\src checkout -q d5c266cfb96533445cc65041eda2f8a9b0d4d3b6 }
    Invoke-Checked "zonos3 ggml submodule" { git -C venvs\zonos3\src submodule update --init servers/ggml/ggml }
    # Apply the patch, or confirm it is already applied; anything else is fatal (a silent skip
    # would build a 4-thread CPU backbone with no error).
    git -C venvs\zonos3\src apply --check --ignore-whitespace ..\..\..\patches\zonos3_mini_ggml.patch 2>$null
    if ($LASTEXITCODE -eq 0) { Invoke-Checked "patch zonos3" { git -C venvs\zonos3\src apply --ignore-whitespace ..\..\..\patches\zonos3_mini_ggml.patch } }
    else {
        git -C venvs\zonos3\src apply -R --check --ignore-whitespace ..\..\..\patches\zonos3_mini_ggml.patch 2>$null
        if ($LASTEXITCODE -ne 0) { throw "zonos3_mini: patches/zonos3_mini_ggml.patch neither applies nor is already applied" }
    }
    $g = (Resolve-Path "venvs\zonos3\src\servers\ggml").Path
    $cuda = $z3nvcc
    Invoke-Checked "build zonos3 cpu" { cmd /c "call `"$($vcvars.FullName)`" >nul && cmake -S `"$g`" -B `"$g\build-cpu`" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl && cmake --build `"$g\build-cpu`" -j 16 --target zonos3-server" }
    New-Item -ItemType Directory -Force venvs\zonos3\bin-cpu | Out-Null
    Copy-Item "$g\build-cpu\zonos3-server.exe", "$g\build-cpu\bin\*.dll" venvs\zonos3\bin-cpu\ -ErrorAction SilentlyContinue
    Copy-Item "$g\build-cpu\*.dll" venvs\zonos3\bin-cpu\ -ErrorAction SilentlyContinue
    if ($cuda) {
        $cudaRoot = Split-Path (Split-Path $cuda.FullName)
        # nvcc goes in by full path: a `set PATH=...;%PATH%` inside this one cmd line would expand
        # %PATH% BEFORE vcvars runs and drop cl from PATH.
        Invoke-Checked "build zonos3 cuda" { cmd /c "call `"$($vcvars.FullName)`" >nul && cmake -S `"$g`" -B `"$g\build-cuda`" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl `"-DCMAKE_CUDA_COMPILER=$($cuda.FullName)`" `"-DCUDAToolkit_ROOT=$cudaRoot`" `"-DCMAKE_CUDA_ARCHITECTURES=86;120`" && cmake --build `"$g\build-cuda`" -j 16 --target zonos3-server" }
        New-Item -ItemType Directory -Force venvs\zonos3\bin-cuda | Out-Null
        Copy-Item "$g\build-cuda\zonos3-server.exe" venvs\zonos3\bin-cuda\
        Get-ChildItem "$g\build-cuda" -Recurse -Filter *.dll | Copy-Item -Destination venvs\zonos3\bin-cuda\
        # bundle the CUDA runtime so the server does not depend on PATH order
        Copy-Item "$cudaRoot\bin\x64\cudart64_*.dll", "$cudaRoot\bin\x64\cublas*64_*.dll" venvs\zonos3\bin-cuda\ -ErrorAction SilentlyContinue
    } else { Write-Host "zonos3_mini: no CUDA 13 toolkit (nvcc) -- cpu only" -ForegroundColor Yellow }
    Invoke-Checked "download zonos3 weights" { & "venvs\zonos3\Scripts\python.exe" -c "from huggingface_hub import snapshot_download as d; d('Zyphra/ZONOS3-Mini', revision='45deee5735477ed11a327e248294c466194c89e9', local_dir='venvs/zonos3/weights', allow_patterns=['gguf/zonos3-ptq.gguf','gguf/zac-keep2.gguf','gguf/spk-encoder.gguf','gguf/zac-encoder.gguf','gguf/ssl-teacher.gguf','gguf/voices/*'])" }
    foreach ($f in "venvs\zonos3\bin-cpu\zonos3-server.exe", "venvs\zonos3\weights\gguf\zonos3-ptq.gguf", "venvs\zonos3\weights\gguf\zac-keep2.gguf") {
        if (-not (Test-Path $f)) { throw "zonos3_mini: install incomplete, missing $f" }
    }
    if ($cuda -and -not (Test-Path "venvs\zonos3\bin-cuda\zonos3-server.exe")) { throw "zonos3_mini: install incomplete, cuda build missing" }
    Set-Content -Path "venvs\zonos3\.install-complete" -Value "d5c266c / weights 45deee5"
    Write-Host "zonos3_mini: ok (cloning needs ffmpeg on PATH to decode the reference)" -ForegroundColor Green
} else {
    Write-Host "zonos3_mini: already installed" -ForegroundColor Gray
}

Step "Underdog Woof (pure-numpy runtime, no torch; code + weights pinned in runners/woof_runner.py)"
if (-not (Want "woof")) { Write-Host "woof: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\woof\Scripts\python.exe")) {
    # The HF repo ships the underdog_woof package next to the weights; the runner
    # snapshot-downloads the pinned revision and imports it from there.
    Invoke-Checked "uv venv woof" { uv venv venvs\woof --python 3.11 }
    Invoke-Checked "uv pip install woof deps" { uv pip install --python venvs\woof\Scripts\python.exe numpy soundfile psutil "huggingface-hub>=0.36" }
    Write-Host "woof: ok" -ForegroundColor Green
} else {
    Write-Host "woof: already installed" -ForegroundColor Gray
}

Step "VoxMel 0.6B + 0.3B (torch; source pinned at 2588e79; weights + Vocos pinned in runners/voxmel_runner.py)"
if (-not (Want "voxmel")) { Write-Host "voxmel: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\voxmel\Scripts\python.exe")) {
    Invoke-Checked "uv venv voxmel" { uv venv venvs\voxmel --python 3.11 }
    Invoke-Checked "git clone voxmel" { git clone https://github.com/VoxDance-Lab/VoxMel venvs\voxmel\src }
    Invoke-Checked "checkout voxmel" { git -C venvs\voxmel\src checkout 2588e79a28ca1722bb40c43815c7aae19ef9945b }
    # requirements pin transformers 4.41.1 / numpy 1.26.0; install them as-is.
    Invoke-Checked "uv pip install voxmel" { uv pip install --python venvs\voxmel\Scripts\python.exe -e venvs\voxmel\src soundfile psutil hf_xet }
    # cu128 wheels for Blackwell (RTX 5090, sm_120), LAST: requirements resolve PyPI's CPU torch.
    Invoke-Checked "torch cu128 for voxmel" { uv pip install --python venvs\voxmel\Scripts\python.exe --reinstall-package torch --reinstall-package torchaudio torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128 }
    Write-Host "voxmel: ok" -ForegroundColor Green
} else {
    Write-Host "voxmel: already installed" -ForegroundColor Gray
}

Step "tiny-voca (4.5M params, torch; source + dizione + weights pinned)"
if (-not (Want "tinyvoca")) { Write-Host "tinyvoca: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\tinyvoca\Scripts\python.exe")) {
    Invoke-Checked "uv venv tinyvoca" { uv venv venvs\tinyvoca --python 3.11 }
    Invoke-Checked "git clone tinyvoca" { git clone https://github.com/n4ze3m/tiny-voca venvs\tinyvoca\src\tiny-voca }
    Invoke-Checked "checkout tinyvoca" { git -C venvs\tinyvoca\src\tiny-voca checkout b8703fea86b88e0e6d3e225dfd244aea7b453e13 }
    # dizione = the author's phonemizer; the checkpoint fingerprints it, so pin the commit.
    Invoke-Checked "uv pip install tinyvoca" { uv pip install --python venvs\tinyvoca\Scripts\python.exe -e venvs\tinyvoca\src\tiny-voca "dizione @ git+https://github.com/n4ze3m/dizione@f8629fe989f3d0db5f440f9b3c6f0154f2e6110f" huggingface-hub soundfile psutil }
    Invoke-Checked "download tinyvoca weights" { & "venvs\tinyvoca\Scripts\python.exe" -c "from huggingface_hub import snapshot_download as d; d('n4ze3m/tiny-voca', revision='5131e959f6da837cb855b02694341efbdba6fdf0', local_dir='venvs/tinyvoca/src/weights', ignore_patterns=['samples/*','onnx/*'])" }
    # cu128 wheels for Blackwell (RTX 5090, sm_120), LAST. PyPI's Windows torch is CPU-only.
    Invoke-Checked "torch cu128 for tinyvoca" { uv pip install --python venvs\tinyvoca\Scripts\python.exe torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128 }
    Write-Host "tinyvoca: ok" -ForegroundColor Green
} else {
    Write-Host "tinyvoca: already installed" -ForegroundColor Gray
}

Step "SteerTTS (23.1M + 17.6M flow refiner; steertts + steertts_noflow share this venv)"
if (-not (Want "steertts")) { Write-Host "steertts: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\steertts\Scripts\python.exe")) {
    Invoke-Checked "uv venv steertts" { uv venv venvs\steertts --python 3.11 }
    Invoke-Checked "uv pip install hf hub" { uv pip install --python venvs\steertts\Scripts\python.exe "huggingface-hub>=0.36" psutil }
    # The HF repo IS the package (pyproject + steertts/ + weights). Pinned SHA; the
    # stale build/ and egg-info/ copies and the leaderboard Docker harness are skipped.
    Invoke-Checked "download steertts" { & "venvs\steertts\Scripts\python.exe" -c "from huggingface_hub import snapshot_download as d; d('WhissleAI/steer-tts', revision='53b28c07778519df0103f35d188656c5cdc3232a', local_dir='venvs/steertts/src/steer-tts', ignore_patterns=['build/*','*.egg-info/*','leaderboard/*','samples/*'])" }
    # [all] adds transformers==5.19.0 (WavLM speaker encoder for cloning) + parselmouth.
    Invoke-Checked "uv pip install steertts" { uv pip install --python venvs\steertts\Scripts\python.exe "venvs\steertts\src\steer-tts[all]" }
    # cu128 wheels for Blackwell (RTX 5090, sm_120), LAST: the package pulls PyPI's CPU
    # torch 2.11. torchaudio (vocos dep) must match the torch version.
    Invoke-Checked "torch cu128 for steertts" { uv pip install --python venvs\steertts\Scripts\python.exe torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128 }
    Write-Host "steertts: ok" -ForegroundColor Green
} else {
    Write-Host "steertts: already installed" -ForegroundColor Gray
}

Step "Vaniq-Edge (8.5M VITS, one fixed voice)"
if (-not (Want "vaniq")) { Write-Host "vaniq: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\vaniq\Scripts\python.exe")) {
    Invoke-Checked "uv venv vaniq" { uv venv venvs\vaniq --python 3.11 }
    # Deps mirror the repo's requirements.txt (minus torch, installed below). Same
    # phonemizer + espeakng-loader frontend as inflect/kittentts, so no new risk.
    Invoke-Checked "uv pip install vaniq deps" { uv pip install --python venvs\vaniq\Scripts\python.exe "huggingface-hub>=0.36" "numpy>=1.26,<3" "scipy>=1.13" "soundfile>=0.13" "phonemizer>=3.3" "espeakng-loader>=0.2.4" "num2words>=0.5.14" "Unidecode>=1.3.8" psutil }
    # cu128 wheels for Blackwell (RTX 5090, sm_120). PyPI's Windows torch is CPU-only.
    Invoke-Checked "torch cu128 for vaniq" { uv pip install --python venvs\vaniq\Scripts\python.exe torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128 }
    # Not a PyPI package — the HF repo ships inference.py plus a vendored copy of the
    # original jaywalnut310/vits tree under vits_core/. Pinned to the v1.0.1 SHA (young
    # repo, still patching). ~36 MB of weights; assets/samples/onnx/filelists skipped.
    # monotonic_align/build is skipped deliberately: it holds a prebuilt Cython .so for
    # linux-x86_64 + cp312 ONLY, which is unimportable on Windows, on Mac, and on any
    # Python that isn't 3.12. It is training-only code (models.py uses maximum_path in
    # the training forward, never in infer()), so the runner stubs the module out.
    Invoke-Checked "download vaniq weights" { & "venvs\vaniq\Scripts\python.exe" -c "from huggingface_hub import snapshot_download as d; d('Abiray/Vaniq-Edge', revision='b44ba2107983b7bc0704ffe52f4a3c3ef2a7ca86', local_dir='venvs/vaniq/src/Vaniq-Edge', ignore_patterns=['assets/*','samples/*','onnx/*','vits_core/filelists/*','vits_core/resources/*','vits_core/monotonic_align/build/*','vits_core/*.ipynb'])" }
    Write-Host "vaniq: ok" -ForegroundColor Green
} else {
    Write-Host "vaniq: already installed" -ForegroundColor Gray
}

Step "SupraTTS-0.1-Beta (Glow-TTS + HiFi-GAN, one fixed voice)"
if (-not (Want "supratts")) { Write-Host "supratts: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\supratts\Scripts\python.exe")) {
    Invoke-Checked "uv venv supratts" { uv venv venvs\supratts --python 3.11 }
    # Same coqui-tts + pins as the coqui stanza: transformers<5 because TTS/__init__
    # imports XTTS, which needs transformers.pytorch_utils.isin_mps_friendly (gone in 5.x).
    Invoke-Checked "uv pip install supratts deps" { uv pip install --python venvs\supratts\Scripts\python.exe coqui-tts soundfile numpy "transformers>=4.45,<5.0" }
    # cu128 LAST, and torch<2.9 (2.9 routes torchaudio IO through torchcodec + FFmpeg DLLs).
    Invoke-Checked "torch cu128 for supratts" { uv pip install --python venvs\supratts\Scripts\python.exe --reinstall "torch<2.9" "torchaudio<2.9" --index-url https://download.pytorch.org/whl/cu128 }
    # Not a PyPI package — the HF repo ships infer_v2.py (FlareGlowTTS) + full training
    # checkpoints (~1.4 GB incl. optimizer state). Pinned to the 2026-09-28 SHA.
    Invoke-Checked "download supratts weights" { & "venvs\supratts\Scripts\python.exe" -c "from huggingface_hub import snapshot_download as d; d('SupraLabs/SupraTTS-0.1-Beta', revision='49d39b7b53f75c47199fb5f1b7650b0ae7e5d874', local_dir='venvs/supratts/src/SupraTTS-0.1-Beta', ignore_patterns=['*.wav'])" }
    # Coqui's espeak phonemizer needs an espeak-ng EXECUTABLE on PATH (espeakng-loader
    # ships only the DLL). Admin-extract the official MSI into the venv — no system
    # install, no UAC. The runner wires PATH + ESPEAK_DATA_PATH itself.
    $msi = Join-Path $env:TEMP "espeak-ng-1.52.0.msi"
    Invoke-Checked "download espeak-ng msi" { Invoke-WebRequest "https://github.com/espeak-ng/espeak-ng/releases/download/1.52.0/espeak-ng.msi" -OutFile $msi }
    $stage = Join-Path $env:TEMP "espeak-ng-extract"
    Start-Process msiexec -ArgumentList "/a `"$msi`" /qn TARGETDIR=`"$stage`"" -Wait
    Move-Item (Join-Path $stage "eSpeak NG") "venvs\supratts\espeak-ng"
    Remove-Item -Recurse -Force $stage
    Write-Host "supratts: ok" -ForegroundColor Green
} else {
    Write-Host "supratts: already installed" -ForegroundColor Gray
}

Step "Audio8 TTS Preview (0.6B base eager + ScrappyLabs compiled fastpath + 0.1B share this venv)"
if (-not (Want "audio8")) { Write-Host "audio8: skipped (not in install filter)" -ForegroundColor DarkGray
} else {
if (-not (Test-Path "venvs\audio8\Scripts\python.exe")) {
    Invoke-Checked "uv venv audio8" { uv venv venvs\audio8 --python 3.11 }
    # transformers is PINNED, not floored: the checkpoint ships its modeling code via
    # trust_remote_code written against the 4.57.x generate/cache API, and a free
    # resolve picks transformers 5.x, which loads the weights but breaks the custom
    # arktts generate path far from the error site. Upstream flags this too.
    Invoke-Checked "uv pip install audio8 deps" { uv pip install --python venvs\audio8\Scripts\python.exe "transformers==4.57.5" "tokenizers>=0.20" "soundfile>=0.12" "safetensors>=0.4" "numpy<3" huggingface_hub psutil }
    # cu128 wheels for Blackwell (RTX 5090, sm_120). PyPI's Windows torch is CPU-only.
    Invoke-Checked "torch cu128 for audio8" { uv pip install --python venvs\audio8\Scripts\python.exe torch torchaudio --index-url https://download.pytorch.org/whl/cu128 }
    # The compiled fastpath variant needs Triton, which torch.compile/inductor drives.
    # PyPI `triton` is Linux-only; `triton-windows` is the community Windows wheel.
    # Without it, compile_mode dies with TritonMissing and the fastpath row is just
    # eager speed (~0.7x RTFx) wearing the compiled label.
    Invoke-Checked "triton-windows (torch.compile backend)" { uv pip install --python venvs\audio8\Scripts\python.exe triton-windows }
    Write-Host "audio8: venv ok" -ForegroundColor Green
} else {
    Write-Host "audio8: venv already installed" -ForegroundColor Gray
}
# Per-CHECKPOINT guards, deliberately outside the venv check. The venv-existence
# guard alone means a rig that installed audio8 before a checkpoint was added would
# silently never download it, and the missing-dir error only surfaces at bench time.
# 0.6B base weights (~1.1 GB); the fastpath repo is inference CODE ONLY
# (fast_arktts.py + example/benchmark) -- no weights of its own, so the runner points
# it at the 0.6B checkpoint and both rows are the same weights, different engine.
if (-not (Test-Path "venvs\audio8\src\Audio8-TTS-Preview-0.6b")) {
    Invoke-Checked "download audio8 0.6B weights" { & "venvs\audio8\Scripts\python.exe" -c "from huggingface_hub import snapshot_download as d; d('Audio8/Audio8-TTS-Preview-0.6b', local_dir='venvs/audio8/src/Audio8-TTS-Preview-0.6b', ignore_patterns=['*.jpeg','*.png','samples/*'])" }
}
if (-not (Test-Path "venvs\audio8\src\fastpath")) {
    Invoke-Checked "download audio8 fastpath code" { & "venvs\audio8\Scripts\python.exe" -c "from huggingface_hub import snapshot_download as d; d('scrappylabsai/audio8-tts-fastpath', local_dir='venvs/audio8/src/fastpath')" }
}
# 0.1B (~1.7 GB): a DIFFERENT, smaller checkpoint -- Falcon-H1 hybrid slow AR
# (attention + Mamba) where the 0.6B's is plain attention. Falcon-H1 itself ships in the
# pinned transformers 4.57.5, so the checkpoint loads with no extra install. It does NOT
# run at full speed: without mamba-ssm + causal-conv1d (neither has a Windows wheel)
# transformers falls back to a naive Python loop over Mamba timesteps. Correct output,
# ~0.35x RTFx on a 5090. Install those two on Linux to get the real number.
if (-not (Test-Path "venvs\audio8\src\Audio8-TTS-Preview-0.1b")) {
    Invoke-Checked "download audio8 0.1B weights" { & "venvs\audio8\Scripts\python.exe" -c "from huggingface_hub import snapshot_download as d; d('Audio8/Audio8-TTS-Preview-0.1b', local_dir='venvs/audio8/src/Audio8-TTS-Preview-0.1b', ignore_patterns=['*.jpeg','*.png','samples/*'])" }
}
# Realistic 0.6B: weights-only fine-tune of the Preview 0.6B (same code + codec).
# Pinned to the benched revision: it loads with trust_remote_code, so an unpinned
# download would execute whatever modeling code the repo holds at install time.
if (-not (Test-Path "venvs\audio8\src\Audio8-TTS-Realistic-0.6b")) {
    Invoke-Checked "download audio8 Realistic 0.6B weights" { & "venvs\audio8\Scripts\python.exe" -c "from huggingface_hub import snapshot_download as d; d('Edge0/Audio8-TTS-Realistic-0.6b', revision='1e857568bfd4f02931aca3988ee773a44d2d26d3', local_dir='venvs/audio8/src/Audio8-TTS-Realistic-0.6b', ignore_patterns=['*.jpeg','*.png','assets/*'])" }
}
Write-Host "audio8: ok (0.6B base + fastpath + 0.1B + Realistic 0.6B via --variant; first fastpath run compiles ~370s, then inductor-cached)" -ForegroundColor Green
}

Step "ChatterBox-TTS (base 1.2B + Turbo ~744M share this venv)"
if (-not (Want "chatterbox")) { Write-Host "chatterbox: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\chatterbox\Scripts\python.exe")) {
    Invoke-Checked "uv venv chatterbox" { uv venv venvs\chatterbox --python 3.11 }
    Invoke-Checked "uv pip install chatterbox" { uv pip install --python venvs\chatterbox\Scripts\python.exe chatterbox-tts soundfile numpy }
    # perth (ChatterBox's audio watermarker) imports pkg_resources, which was removed
    # in setuptools 80+. Pin to <80 to keep the import working.
    Invoke-Checked "setuptools<80 (perth watermarker compat)" { uv pip install --python venvs\chatterbox\Scripts\python.exe "setuptools<80" }
    # Chatterbox Turbo (~744M GPT2-based AR model, Dec 2025). Same venv, same runner
    # dispatched via --variant turbo. Weights auto-download from ResembleAI/chatterbox-turbo
    # on first use; the turbo checkpoint uses the base tokenizer from ResembleAI/chatterbox.
    # cu128 wheels for Blackwell (RTX 5090, sm_120).
    Invoke-Checked "torch cu128 for chatterbox" { uv pip install --python venvs\chatterbox\Scripts\python.exe --reinstall torch torchaudio --index-url https://download.pytorch.org/whl/cu128 }
    Write-Host "chatterbox: ok (base 1.2B GPU-targeted + Turbo ~744M AR; both via --variant)" -ForegroundColor Green
} else {
    Write-Host "chatterbox: already installed" -ForegroundColor Gray
}

Step "F5-TTS"
if (-not (Want "f5tts")) { Write-Host "f5tts: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\f5tts\Scripts\python.exe")) {
    Invoke-Checked "uv venv f5tts" { uv venv venvs\f5tts --python 3.11 }
    Invoke-Checked "uv pip install f5-tts" { uv pip install --python venvs\f5tts\Scripts\python.exe f5-tts soundfile numpy }
    # torch 2.12+ routes torchaudio.load() through torchcodec, which needs
    # FFmpeg shared DLLs (not just ffmpeg.exe). HF datasets 3.0+ also pulls in
    # torchcodec via its audio feature. Pin datasets<3.0 and the runner
    # monkey-patches torchaudio.load to use soundfile directly.
    Invoke-Checked "datasets<3.0 (avoid torchcodec import)" { uv pip install --python venvs\f5tts\Scripts\python.exe "datasets<3.0" }
    # f5-tts pins hydra-core 1.0.7 + omegaconf 2.0.6 which trip on Python 3.11's
    # stricter dataclass rules (mutable default ValueError). Bump to versions
    # that accept frozen field types.
    Invoke-Checked "hydra-core/omegaconf py3.11 fix" { uv pip install --python venvs\f5tts\Scripts\python.exe --upgrade "hydra-core>=1.3" "omegaconf>=2.3" }
    Write-Host "f5tts: ok (GPU-targeted - expect under 0.1x RTF on CPU)" -ForegroundColor Green
} else {
    Write-Host "f5tts: already installed" -ForegroundColor Gray
}

Step "WavTTS 0.67B (cwx-worst-one/worstchan, MIT code / CC-BY-NC-4.0 weights, raw-waveform DiT, 16kHz, zero-shot cloning)"
if (-not (Want "wavtts")) { Write-Host "wavtts: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\wavtts\Scripts\python.exe")) {
    Invoke-Checked "uv venv wavtts" { uv venv venvs\wavtts --python 3.11 }
    if (-not (Test-Path "venvs\wavtts\src")) {
        Invoke-Checked "git clone WavTTS" { git clone https://github.com/cwx-worst-one/WavTTS venvs\wavtts\src }
    }
    # WavTTS is built on the F5-TTS codebase. Install Blackwell cu128 torch FIRST (RTX 5090,
    # sm_120) so the editable install sees torch>=2.0 satisfied and doesn't pull a CPU build.
    Invoke-Checked "torch cu128 for wavtts" { uv pip install --python venvs\wavtts\Scripts\python.exe torch torchaudio --index-url https://download.pytorch.org/whl/cu128 }
    # Editable wavtts package. It hard-deps torchcodec (a Windows wheel installs, but the
    # runner monkey-patches torchaudio.load to soundfile so torchcodec stays dormant — same
    # FFmpeg-DLL dodge as f5tts). numpy<2.0 + pydantic<=2.10.6 are pinned by the package.
    Invoke-Checked "uv pip install wavtts" { uv pip install --python venvs\wavtts\Scripts\python.exe -e venvs\wavtts\src }
    Write-Host "wavtts: ok (16kHz raw-waveform DiT; checkpoint auto-downloads from HF on first run)" -ForegroundColor Green
} else {
    Write-Host "wavtts: already installed" -ForegroundColor Gray
}

Step "Coqui XTTS-v2 (idiap fork)"
if (-not (Want "coqui")) { Write-Host "coqui: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\coqui\Scripts\python.exe")) {
    Invoke-Checked "uv venv coqui" { uv venv venvs\coqui --python 3.11 }
    # Original coqui-ai/TTS is archived; idiap/coqui-ai-TTS is the maintained fork.
    # PyPI package name is `coqui-tts` (not `TTS` - the old name is squatted).
    Invoke-Checked "uv pip install coqui-tts" { uv pip install --python venvs\coqui\Scripts\python.exe coqui-tts soundfile numpy }
    # Pin transformers<5.0 because XTTS imports `isin_mps_friendly` from
    # transformers.pytorch_utils which was removed in transformers 5.x.
    Invoke-Checked "pin transformers<5.0" { uv pip install --python venvs\coqui\Scripts\python.exe "transformers>=4.45,<5.0" }
    # Pin torch<2.9 because Coqui requires torchcodec for audio IO starting with
    # torch 2.9 / torchaudio 2.9, and torchcodec needs FFmpeg shared DLLs which
    # don't ship with the typical Windows FFmpeg static build. torch 2.8 still
    # uses the soundfile backend directly. CPU wheels by default - swap to CUDA
    # later via: uv pip install --python venvs\coqui\Scripts\python.exe --reinstall "torch<2.9" "torchaudio<2.9" --index-url https://download.pytorch.org/whl/cu128
    Invoke-Checked "pin torch<2.9" { uv pip install --python venvs\coqui\Scripts\python.exe "torch<2.9" "torchaudio<2.9" }
    Write-Host "coqui: ok (XTTS-v2 ~2GB downloads on first use; non-commercial CPML license)" -ForegroundColor Green
} else {
    Write-Host "coqui: already installed" -ForegroundColor Gray
}

Step "VibeVoice-Realtime-0.5B (community fork)"
if (-not (Want "vibevoice")) { Write-Host "vibevoice: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\vibevoice\Scripts\python.exe")) {
    Invoke-Checked "uv venv vibevoice" { uv venv venvs\vibevoice --python 3.11 }
    # The official microsoft/VibeVoice repo was taken down then partially restored
    # WITHOUT code. The community fork keeps the original code and added a
    # working streaming variant in 2025-12-04. The pypi `vibevoice==0.0.1` ships
    # the base architecture only (no streaming class), so install from the fork.
    Invoke-Checked "vibevoice (community fork)" {
        uv pip install --python venvs\vibevoice\Scripts\python.exe `
            "git+https://github.com/vibevoice-community/VibeVoice" torch soundfile numpy
    }
    # bitsandbytes for the 7B Q8 weights (Linux Q8 path); harmless on Windows.
    Invoke-Checked "bitsandbytes for vibevoice 7b Q8" { uv pip install --python venvs\vibevoice\Scripts\python.exe "bitsandbytes>=0.48.1" }
    Write-Host "vibevoice: ok (voice .pt presets auto-download on first use to ~/.cache/vibevoice-voices)" -ForegroundColor Green
} else {
    Write-Host "vibevoice: already installed" -ForegroundColor Gray
}

Step "OmniVoice (k2-fsa, 600+ languages)"
if (-not (Want "omnivoice")) { Write-Host "omnivoice: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\omnivoice\Scripts\python.exe")) {
    Invoke-Checked "uv venv omnivoice" { uv venv venvs\omnivoice --python 3.11 }
    Invoke-Checked "uv pip install omnivoice" { uv pip install --python venvs\omnivoice\Scripts\python.exe omnivoice soundfile numpy }
    # GPU-targeted (diffusion LM); cu128 wheels for Blackwell (RTX 5090, sm_120).
    Invoke-Checked "torch cu128 for omnivoice" { uv pip install --python venvs\omnivoice\Scripts\python.exe --reinstall torch torchaudio --index-url https://download.pytorch.org/whl/cu128 }
    Write-Host "omnivoice: ok (zero-shot cloning, 600+ langs, weights auto-download from HF on first use)" -ForegroundColor Green
} else {
    Write-Host "omnivoice: already installed" -ForegroundColor Gray
}

Step "Reverb-TTS (Software Mansion, 297M distilled OmniVoice, presets + cloning)"
if (-not (Want "reverb")) { Write-Host "reverb: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not ((Test-Path "venvs\reverb\Scripts\python.exe") -and $(& "venvs\reverb\Scripts\python.exe" -c "import reverb_tts, soundfile, torch; assert torch.version.cuda" 2>$null; $LASTEXITCODE -eq 0))) {
    # Gate on the import (incl. the cu128 torch step), not the interpreter: a failed
    # install leaves a bare venv that would otherwise read as "already installed".
    if (-not (Test-Path "venvs\reverb\Scripts\python.exe")) { Invoke-Checked "uv venv reverb" { uv venv venvs\reverb --python 3.11 } }
    Invoke-Checked "uv pip install reverb-tts" { uv pip install --python venvs\reverb\Scripts\python.exe "reverb-tts==1.0.0" soundfile numpy }
    # cu128 torch LAST (Blackwell sm_120); PyPI torch on Windows is CPU-only.
    Invoke-Checked "torch cu128 for reverb" { uv pip install --python venvs\reverb\Scripts\python.exe --reinstall torch torchaudio --index-url https://download.pytorch.org/whl/cu128 }
    Write-Host "reverb: ok (16 presets + cloning, weights auto-download from HF on first use)" -ForegroundColor Green
} else {
    Write-Host "reverb: already installed" -ForegroundColor Gray
}

Step "ZipVoice (k2-fsa, 123M, flow matching, zero-shot cloning)"
if (-not (Want "zipvoice")) { Write-Host "zipvoice: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\zipvoice\Scripts\python.exe")) {
    # No pip wheel — source clone + editable install. Same lab as OmniVoice.
    # pyproject.toml in the repo has no [build-system]; we patch it during clone.
    Invoke-Checked "uv venv zipvoice" { uv venv venvs\zipvoice --python 3.11 }
    if (-not (Test-Path "venvs\zipvoice\src")) {
        Invoke-Checked "git clone zipvoice" { git clone --depth 1 https://github.com/k2-fsa/ZipVoice venvs\zipvoice\src }
    }
    # Patch pyproject.toml so editable install works (upstream has no [build-system]).
    $pj = "venvs\zipvoice\src\pyproject.toml"
    if (-not (Select-String -Path $pj -Pattern "\[build-system\]" -Quiet)) {
        $patch = "[build-system]`nbuild-backend = `"setuptools.build_meta`"`nrequires = [`"setuptools>=61`"]`n`n[project]`nname = `"zipvoice`"`nversion = `"0.1.0`"`n`n[tool.setuptools.packages.find]`ninclude = [`"zipvoice*`"]`n`n"
        $existing = Get-Content $pj -Raw
        Set-Content $pj ($patch + $existing)
    }
    Invoke-Checked "uv pip install zipvoice editable" { uv pip install --python venvs\zipvoice\Scripts\python.exe -e venvs\zipvoice\src }
    Invoke-Checked "uv pip install zipvoice requirements" { uv pip install --python venvs\zipvoice\Scripts\python.exe -r venvs\zipvoice\src\requirements.txt }
    # cu128 wheels for Blackwell (RTX 5090, sm_120). k2 is NOT required for inference.
    # Pin to 2.8.0: torchaudio>=2.9.0 requires torchcodec which has no Windows wheels.
    Invoke-Checked "torch cu128 for zipvoice" { uv pip install --python venvs\zipvoice\Scripts\python.exe "torch==2.8.0+cu128" "torchaudio==2.8.0+cu128" --index-url https://download.pytorch.org/whl/cu128 }
    Write-Host "zipvoice: ok (zero-shot cloning zh+en, 123M, weights auto-download from HF on first use)" -ForegroundColor Green
} else {
    Write-Host "zipvoice: already installed" -ForegroundColor Gray
}

Step "VoxCPM-0.5B (OpenBMB, multilingual cloning)"
if (-not (Want "voxcpm")) { Write-Host "voxcpm: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\voxcpm\Scripts\python.exe")) {
    # voxcpm requires Python >=3.10 <3.13 and torch >=2.5 with CUDA >=12.
    Invoke-Checked "uv venv voxcpm" { uv venv venvs\voxcpm --python 3.11 }
    Invoke-Checked "uv pip install voxcpm" { uv pip install --python venvs\voxcpm\Scripts\python.exe voxcpm soundfile numpy }
    # cu128 wheels for Blackwell (RTX 5090, sm_120).
    Invoke-Checked "torch cu128 for voxcpm" { uv pip install --python venvs\voxcpm\Scripts\python.exe --reinstall torch torchaudio --index-url https://download.pytorch.org/whl/cu128 }
    Write-Host "voxcpm: ok (zero-shot cloning, 0.5B variant; runner uses openbmb/VoxCPM-0.5B)" -ForegroundColor Green
} else {
    Write-Host "voxcpm: already installed" -ForegroundColor Gray
}

Step "Magpie-TTS Multilingual 357M (NVIDIA NeMo, predefined voices, 9 langs)"
if (-not (Want "magpie")) { Write-Host "magpie: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\magpie\Scripts\python.exe")) {
    Invoke-Checked "uv venv magpie" { uv venv venvs\magpie --python 3.11 }
    # nemo_toolkit[tts] pulls nemo_text_processing -> pynini, which has no Windows
    # wheel and needs OpenFST + bazel + MSVC to build from source. Skip the [tts]
    # extra; install NeMo core + safe TTS deps + the [asr]-equivalent set
    # individually (NeMo's eager imports drag in TTS->audio_codec->ASR->lhotse
    # ->pyannote->IPython even if you only want MagpieTTSModel). Runner calls
    # do_tts(apply_TN=False) to avoid the pynini-using code path at inference.
    Invoke-Checked "uv pip install nemo_toolkit (core, no [tts])" { uv pip install --python venvs\magpie\Scripts\python.exe nemo_toolkit }
    # NeMo core deps (lightning pinned to <=2.4 per NeMo's requirements_lightning.txt).
    # Pin hydra-core>=1.3 + omegaconf>=2.3 — nemo_toolkit's default resolver picks
    # hydra-core 1.0.7 / omegaconf 2.0.6 which trip on Python 3.11's stricter
    # dataclass rules ("mutable default ... Override"). Same fix as f5tts/indextts.
    Invoke-Checked "uv pip install nemo core deps" { uv pip install --python venvs\magpie\Scripts\python.exe "hydra-core>=1.3" "omegaconf>=2.3" "lightning>2.2.1,<=2.4.0" "pytorch-lightning>2.2.1,<=2.4.0" fiddle cloudpickle wrapt "ruamel.yaml" wget braceexpand webdataset huggingface_hub editdistance "jiwer>=3.1.0,<4.0.0" "peft<=0.18.0" wandb sacremoses "sentencepiece<1.0.0" "datasets>=3.2.0" inflect }
    Invoke-Checked "uv pip install nemo TTS safe deps" { uv pip install --python venvs\magpie\Scripts\python.exe attrdict "cdifflib==1.2.6" einops kornia librosa matplotlib nltk pandas seaborn }
    # NeMo telemetry trio - required at import time even if not used.
    Invoke-Checked "uv pip install nemo nv_one_logger telemetry" { uv pip install --python venvs\magpie\Scripts\python.exe nv_one_logger_core nv_one_logger_training_telemetry nv_one_logger_pytorch_lightning_integration }
    # ASR-eager-import deps pulled by tts.models.audio_codec -> asr.parts.preprocessing.features.
    Invoke-Checked "uv pip install nemo ASR-eager deps" { uv pip install --python venvs\magpie\Scripts\python.exe lhotse pyannote.core pyannote.metrics kaldi-python-io marshmallow optuna pydub pyloudnorm resampy sacrebleu whisper_normalizer ipython }
    # Per-language G2P tokenizers - Magpie's multilingual config instantiates ALL
    # of these at load time even if you only generate English.
    Invoke-Checked "uv pip install nemo per-lang G2P (jieba/pyopenjtalk/etc)" { uv pip install --python venvs\magpie\Scripts\python.exe jieba pypinyin pypinyin-dict janome pyopenjtalk }
    Invoke-Checked "uv pip install magpie-specific deps" { uv pip install --python venvs\magpie\Scripts\python.exe kaldialign soundfile numpy }
    # cu128 wheels for Blackwell (RTX 5090, sm_120). Must come LAST because
    # nv_one_logger / lightning downgrades silently revert torch otherwise.
    Invoke-Checked "torch cu128 for magpie" { uv pip install --python venvs\magpie\Scripts\python.exe --reinstall torch torchaudio --index-url https://download.pytorch.org/whl/cu128 }
    Write-Host "magpie: ok (predefined voices, gated on HF - run 'uvx hf auth login' if not done; apply_TN forced False)" -ForegroundColor Green
} else {
    Write-Host "magpie: already installed" -ForegroundColor Gray
}

Step "Qwen3-TTS-Base 1.7B (Alibaba Qwen, zero-shot cloning, 10 langs)"
if (-not (Want "qwentts")) { Write-Host "qwentts: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\qwentts\Scripts\python.exe")) {
    # qwen-tts requires Python 3.12 per upstream docs (works on 3.13 too but
    # 3.12 is what they test against).
    Invoke-Checked "uv venv qwentts" { uv venv venvs\qwentts --python 3.12 }
    Invoke-Checked "uv pip install qwen-tts" { uv pip install --python venvs\qwentts\Scripts\python.exe qwen-tts soundfile numpy }
    # cu128 wheels for Blackwell (RTX 5090, sm_120). qwen-tts pulls cu12 torch by
    # default; reinstall with the cu128 index AFTER qwen-tts so its deps don't
    # silently downgrade torch back to a non-cu128 build.
    Invoke-Checked "torch cu128 for qwentts" { uv pip install --python venvs\qwentts\Scripts\python.exe --reinstall torch torchaudio --index-url https://download.pytorch.org/whl/cu128 }
    # FlashAttention 2 is recommended upstream for best perf but flash-attn has
    # no first-party Windows wheels - skip it; runner falls back to default
    # SDPA implementation. ~20-40% slower inference but works.
    Write-Host "qwentts: ok (covers 1.7B Base + both 0.6B checkpoints; flash-attn skipped on Windows)" -ForegroundColor Green
} else {
    Write-Host "qwentts: already installed" -ForegroundColor Gray
}

Step "faster-qwen3-tts (CUDA-graph fast path for Qwen3-TTS-Base 1.7B)"
if (-not (Want "qwentts_fast")) { Write-Host "qwentts_fast: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\qwentts_fast\Scripts\python.exe")) {
    Invoke-Checked "uv venv qwentts_fast" { uv venv venvs\qwentts_fast --python 3.11 }
    Invoke-Checked "torch cu128 in qwentts_fast" {
        uv pip install --python venvs\qwentts_fast\Scripts\python.exe `
            --index-url https://download.pytorch.org/whl/cu128 `
            torch torchaudio
    }
    Invoke-Checked "faster-qwen3-tts" {
        uv pip install --python venvs\qwentts_fast\Scripts\python.exe `
            faster-qwen3-tts soundfile numpy
    }
    Write-Host "qwentts_fast: ok (CUDA-graph fast path, same Qwen3-TTS-Base 1.7B weights; CUDA-only)" -ForegroundColor Green
} else {
    Write-Host "qwentts_fast: already installed" -ForegroundColor Gray
}

Step "IndexTTS-2 (Bilibili Index, zero-shot cloning + emotion control)"
if (-not (Want "indextts")) { Write-Host "indextts: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\indextts\Scripts\python.exe")) {
    # No pip wheel - upstream requires source clone. We mirror the neutts/luxtts
    # pattern: venv + clone into venvs\indextts\src + uv pip install -e ...
    # Model weights (IndexTeam/IndexTTS-2) are downloaded by huggingface_hub
    # on first runner call (~5GB), not by this install step.
    Invoke-Checked "uv venv indextts" { uv venv venvs\indextts --python 3.11 }
    if (-not (Test-Path "venvs\indextts\src")) {
        # Pinned: upstream HEAD is now the 2.5-era tree (numpy 2 / torch 2.8); the
        # IndexTTS-2 row was measured on 830f6f8. 2.5 has its own venv below.
        Invoke-Checked "git clone index-tts" { git clone https://github.com/index-tts/index-tts venvs\indextts\src }
        Invoke-Checked "pin index-tts 830f6f8" { git -C venvs\indextts\src checkout -q 830f6f8 }
    }
    Invoke-Checked "uv pip install indextts source" { uv pip install --python venvs\indextts\Scripts\python.exe -e venvs\indextts\src soundfile numpy huggingface_hub }
    # cu128 wheels for Blackwell (RTX 5090, sm_120).
    Invoke-Checked "torch cu128 for indextts" { uv pip install --python venvs\indextts\Scripts\python.exe --reinstall torch torchaudio --index-url https://download.pytorch.org/whl/cu128 }
    # IndexTTS-2 transitively pins omegaconf 2.0.6 (returns None for missing
    # keys instead of raising AttributeError, breaking RepCodec init) and a
    # protobuf >= 4 wheel that conflicts with its own legacy _pb2 stubs.
    Invoke-Checked "omegaconf 2.3 + protobuf 3.20 for indextts" { uv pip install --python venvs\indextts\Scripts\python.exe --upgrade "omegaconf>=2.3" "protobuf<3.21" }
    Write-Host "indextts: ok (zero-shot cloning, wav only, weights auto-download from HF on first use)" -ForegroundColor Green
} else {
    Write-Host "indextts: already installed" -ForegroundColor Gray
}

Step "IndexTTS-2.5 (Bilibili Index, zero-shot cloning, zh/en/ja/es/ar)"
if (-not (Want "indextts25")) { Write-Host "indextts25: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\indextts25\Scripts\python.exe")) {
    # Separate venv from indextts: upstream 2.5 pins numpy 2.2 / torch 2.8, which
    # would change the code the IndexTTS-2 row runs. Weights (IndexTeam/IndexTTS-2.5,
    # ~4 GB) auto-download on first runner call.
    Invoke-Checked "uv venv indextts25" { uv venv venvs\indextts25 --python 3.11 }
    if (-not (Test-Path "venvs\indextts25\src")) {
        Invoke-Checked "git clone index-tts (2.5)" { git clone https://github.com/index-tts/index-tts venvs\indextts25\src }
        Invoke-Checked "pin index-tts d9e41aa" { git -C venvs\indextts25\src checkout -q d9e41aa }
    }
    Invoke-Checked "uv pip install indextts25 source" { uv pip install --python venvs\indextts25\Scripts\python.exe -e venvs\indextts25\src soundfile huggingface_hub }
    # cu128 last (Blackwell sm_120); keep upstream's torch 2.8 pin.
    Invoke-Checked "torch cu128 for indextts25" { uv pip install --python venvs\indextts25\Scripts\python.exe --reinstall "torch==2.8.*" "torchaudio==2.8.*" --index-url https://download.pytorch.org/whl/cu128 }
    Write-Host "indextts25: ok (zero-shot cloning, wav only, weights auto-download from HF on first use)" -ForegroundColor Green
} else {
    Write-Host "indextts25: already installed" -ForegroundColor Gray
}

Step "Ming-3.0-tts 0.5B (inclusionAI, preset voices + cloning, 7 langs)"
if (-not (Want "ming")) { Write-Host "ming: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\ming\Scripts\python.exe")) {
    # Plain repo clone (no package); the runner puts src on sys.path. pynini (text
    # normalization) is skipped -- no usable Windows wheel; the runner disables TN.
    # Weights (inclusionAI/Ming-3.0-tts-0.5B, ~3 GB) auto-download on first call.
    Invoke-Checked "uv venv ming" { uv venv venvs\ming --python 3.11 }
    if (-not (Test-Path "venvs\ming\src")) {
        Invoke-Checked "git clone Ming-3.0-tts" { git clone https://github.com/inclusionAI/Ming-3.0-tts venvs\ming\src }
        Invoke-Checked "pin Ming-3.0-tts e999c39" { git -C venvs\ming\src checkout -q e999c39 }
    }
    Invoke-Checked "uv pip install ming requirements" { uv pip install --python venvs\ming\Scripts\python.exe -r venvs\ming\src\requirements.txt }
    # cu128 last (Blackwell sm_120): upstream pins torch 2.6; 2.8 is the cu128 build used here.
    Invoke-Checked "torch cu128 for ming" { uv pip install --python venvs\ming\Scripts\python.exe --reinstall "torch==2.8.*" "torchaudio==2.8.*" --index-url https://download.pytorch.org/whl/cu128 }
    Write-Host "ming: ok (US_James preset + transcript cloning, weights auto-download from HF on first use)" -ForegroundColor Green
} else {
    Write-Host "ming: already installed" -ForegroundColor Gray
}

# --- Ming-3.0-tts tiny — LINUX-ONLY, intentionally no Windows stanza ---
# requirements-tiny.txt pins torch 2.7.1+cu118 + fla-core/triton (Linux wheels). Benched on
# the Linux-3090 only; see install.sh's ming_tiny stanza.

Step "Dia 1.6B (Nari Labs, Apache 2.0, dialogue + cloning)"
if (-not (Want "dia")) { Write-Host "dia: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\dia\Scripts\python.exe")) {
    Invoke-Checked "uv venv dia" { uv venv venvs\dia --python 3.11 }
    Invoke-Checked "uv pip install dia from git" { uv pip install --python venvs\dia\Scripts\python.exe "git+https://github.com/nari-labs/dia.git" soundfile numpy }
    # Dia's pyproject pulls cu126 torch 2.6; reinstall cu128 for Blackwell (5090, sm_120).
    Invoke-Checked "torch cu128 for dia" { uv pip install --python venvs\dia\Scripts\python.exe --reinstall torch torchaudio --index-url https://download.pytorch.org/whl/cu128 }
    Write-Host "dia: ok (44.1kHz output, CUDA-only on Blackwell, default voice uses fixed seed=42)" -ForegroundColor Green
} else {
    Write-Host "dia: already installed" -ForegroundColor Gray
}

Step "Sesame CSM-1B (conversational speech model, in-context cloning)"
if (-not (Want "sesame")) { Write-Host "sesame: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\sesame\Scripts\python.exe")) {
    # Native transformers support since 4.52.1 - no separate pip package needed.
    # MANUAL APPROVAL gating on HF: visit https://huggingface.co/sesame/csm-1b
    # and click "Ask for access" before first use. After approval lands in your
    # HF account, `hf auth login` will let the runner download weights.
    Invoke-Checked "uv venv sesame" { uv venv venvs\sesame --python 3.11 }
    Invoke-Checked "uv pip install sesame deps" { uv pip install --python venvs\sesame\Scripts\python.exe "transformers>=4.52.1" accelerate soundfile numpy librosa huggingface_hub }
    Invoke-Checked "torch cu128 for sesame" { uv pip install --python venvs\sesame\Scripts\python.exe --reinstall torch torchaudio --index-url https://download.pytorch.org/whl/cu128 }
    Write-Host "sesame: ok (CSM-1B; HF access REQUIRED - request at https://huggingface.co/sesame/csm-1b before running)" -ForegroundColor Green
} else {
    Write-Host "sesame: already installed" -ForegroundColor Gray
}

Step "MARS5-TTS (CAMB.AI, English zero-shot cloning, AGPL-3.0)"
if (-not (Want "mars5")) { Write-Host "mars5: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\mars5\Scripts\python.exe")) {
    # Loaded via torch.hub - no source clone needed. ~1.2GB AR+NAR checkpoints
    # auto-download on first runner call. AGPL-3.0 license: not for commercial
    # use without a separate license from CAMB.AI.
    Invoke-Checked "uv venv mars5" { uv venv venvs\mars5 --python 3.10 }
    # numpy<2.0 pin: MARS5's torch.hub'd code uses np.array(obj, copy=False),
    # which was removed in NumPy 2.0 and raises ValueError at inference time.
    Invoke-Checked "uv pip install mars5 deps" { uv pip install --python venvs\mars5\Scripts\python.exe torch torchaudio librosa vocos encodec safetensors regex soundfile "numpy<2.0" }
    # cu128 wheels for Blackwell (RTX 5090, sm_120).
    Invoke-Checked "torch cu128 for mars5" { uv pip install --python venvs\mars5\Scripts\python.exe --reinstall torch torchaudio --index-url https://download.pytorch.org/whl/cu128 }
    Write-Host "mars5: ok (English only, AGPL-3.0; ref audio must be 1-12s, ~1.2GB weights auto-download on first run)" -ForegroundColor Green
} else {
    Write-Host "mars5: already installed" -ForegroundColor Gray
}

Step "Soprano 80M (ekwek1, Apache 2.0, predefined voice, 32kHz)"
if (-not (Want "soprano")) { Write-Host "soprano: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\soprano\Scripts\python.exe")) {
    Invoke-Checked "uv venv soprano" { uv venv venvs\soprano --python 3.11 }
    if (-not (Test-Path "venvs\soprano\src")) {
        Invoke-Checked "git clone soprano" { git clone --depth 1 https://github.com/ekwek1/soprano venvs\soprano\src }
    }
    Invoke-Checked "uv pip install soprano source" { uv pip install --python venvs\soprano\Scripts\python.exe -e venvs\soprano\src }
    Invoke-Checked "uv pip install soprano deps" { uv pip install --python venvs\soprano\Scripts\python.exe soundfile numpy }
    # Windows CUDA gotcha: soprano pip install pulls CPU-only torch; reinstall cu128 for Blackwell (5090, sm_120).
    Invoke-Checked "torch cu128 for soprano" { uv pip install --python venvs\soprano\Scripts\python.exe --reinstall torch torchaudio --index-url https://download.pytorch.org/whl/cu128 }
    Write-Host "soprano: ok (~80M params, Apache 2.0, predefined voice, 32kHz, English only; weights auto-download from ekwek/Soprano-1.1-80M on first use)" -ForegroundColor Green
} else {
    Write-Host "soprano: already installed" -ForegroundColor Gray
}

Step "Sopro V2 Turbo 120M (Apache-2.0, zero-shot cloning, offline + streaming)"
if (-not (Want "sopro")) { Write-Host "sopro: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\sopro\Scripts\python.exe")) {
    Invoke-Checked "uv venv sopro" { uv venv venvs\sopro --python 3.11 }
    # Pin exactly: v2 shipped five patch releases in its first 11 hours. 2.2.0 is a
    # HARD floor, not just a pin -- the current HF artifacts (unified Vocos) fail to
    # load on <=2.1.1, which still expects vocoder_streaming.safetensors.
    Invoke-Checked "uv pip install sopro" { uv pip install --python venvs\sopro\Scripts\python.exe "sopro==2.2.0" }
    # PyPI's Windows torch wheel is CPU-only. A plain `uv pip install torch
    # --index-url ...` sees that wheel as already satisfied and no-ops, so force
    # both torch packages from cu128 LAST (required for RTX 5090 / sm_120).
    Invoke-Checked "torch cu128 for sopro" {
        uv pip install --python venvs\sopro\Scripts\python.exe `
            --reinstall-package torch --reinstall-package torchaudio `
            torch torchaudio --index-url https://download.pytorch.org/whl/cu128
    }
    Write-Host "sopro: ok (120M, 24kHz, wav-only cloning; offline + streaming weights auto-download on first use)" -ForegroundColor Green
} else {
    Write-Host "sopro: already installed" -ForegroundColor Gray
}

Step "MOSS-TTS-Nano 100M (OpenMOSS/MOSI.AI, Apache 2.0, zero-shot cloning, 48kHz)"
if (-not (Want "moss_tts_nano")) { Write-Host "moss_tts_nano: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\moss_tts_nano\Scripts\python.exe")) {
    # No PyPI wheel that ships the model code — install editable from source clone.
    # Upstream README recommends Python 3.12. The package's setup.py exposes
    # `moss-tts-nano` console-script + top-level py-modules (infer, app, etc.),
    # so an editable install also makes `from moss_tts_nano.defaults import ...`
    # and `import infer` available at the repo root.
    Invoke-Checked "uv venv moss_tts_nano" { uv venv venvs\moss_tts_nano --python 3.12 }
    if (-not (Test-Path "venvs\moss_tts_nano\src")) {
        Invoke-Checked "git clone MOSS-TTS-Nano" { git clone --depth 1 https://github.com/OpenMOSS/MOSS-TTS-Nano venvs\moss_tts_nano\src }
    }
    # Editable install pulls the pyproject deps (torch 2.7, transformers 4.57.1, etc).
    Invoke-Checked "uv pip install moss-tts-nano editable" { uv pip install --python venvs\moss_tts_nano\Scripts\python.exe -e venvs\moss_tts_nano\src }
    # The README notes WeTextProcessing + pynini are optional (the runner sets
    # enable_wetext_processing=0 to skip them). Pynini has no Windows wheel and
    # needs OpenFST/bazel to build, so we deliberately skip both — the upstream
    # text normalizer ("normalize_tts_text") is still applied.
    Invoke-Checked "uv pip install moss_tts_nano deps" { uv pip install --python venvs\moss_tts_nano\Scripts\python.exe soundfile numpy }
    # Upstream pins torch 2.7 (cu126). Reinstall cu128 wheels for Blackwell (5090, sm_120).
    # Pin torch == 2.8.0: 2.9+ routes torchaudio.load() through torchcodec, whose
    # libtorchcodec*.dll needs FFmpeg shared DLLs on PATH (not present on stock
    # Windows). 2.8.0 still uses the soundfile backend.
    Invoke-Checked "torch cu128 for moss_tts_nano" { uv pip install --python venvs\moss_tts_nano\Scripts\python.exe --reinstall "torch==2.8.0" "torchaudio==2.8.0" --index-url https://download.pytorch.org/whl/cu128 }
    Write-Host "moss_tts_nano: ok (~100M params, 48kHz, voice cloning; weights auto-download from OpenMOSS-Team/MOSS-TTS-Nano on first use)" -ForegroundColor Green
} else {
    Write-Host "moss_tts_nano: already installed" -ForegroundColor Gray
}

Step "MOSS-TTS flagship (OpenMOSS, Apache 2.0, 8B Qwen3-backbone zero-shot cloning, 20 langs)"
if (-not (Want "moss_tts")) { Write-Host "moss_tts: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\moss_tts\Scripts\python.exe")) {
    # Source-clone install. Upstream's [torch-runtime] extra pins torch==2.9.1
    # which routes torchaudio.load() through torchcodec — torchcodec's DLL fails
    # to load on Windows without FFmpeg shared libs on PATH. Install everything
    # else from the [torch-runtime] extra, then downgrade torch/torchaudio to
    # 2.8.0 so we get the soundfile backend.
    Invoke-Checked "uv venv moss_tts" { uv venv venvs\moss_tts --python 3.12 }
    if (-not (Test-Path "venvs\moss_tts\src")) {
        Invoke-Checked "git clone MOSS-TTS" { git clone --depth 1 https://github.com/OpenMOSS/MOSS-TTS venvs\moss_tts\src }
    }
    Invoke-Checked "uv pip install moss-tts torch-runtime" {
        uv pip install --python venvs\moss_tts\Scripts\python.exe `
            --extra-index-url https://download.pytorch.org/whl/cu128 `
            -e "venvs\moss_tts\src[torch-runtime]"
    }
    Invoke-Checked "uv pip install moss_tts deps" { uv pip install --python venvs\moss_tts\Scripts\python.exe soundfile }
    # Pin torch == 2.8.0 (avoid torchcodec — see comment above + moss_tts_nano block).
    Invoke-Checked "torch 2.8.0 for moss_tts" { uv pip install --python venvs\moss_tts\Scripts\python.exe --reinstall "torch==2.8.0" "torchaudio==2.8.0" --index-url https://download.pytorch.org/whl/cu128 }
    Write-Host "moss_tts: ok (8B Qwen3 backbone, 20 langs, 24kHz, voice cloning; ~16GB weights auto-download from OpenMOSS-Team/MOSS-TTS on first use)" -ForegroundColor Green
} else {
    Write-Host "moss_tts: already installed" -ForegroundColor Gray
}

Step "Supertonic (Supertone Inc., ONNX, 99M, 31 langs, predefined voices)"
if (-not (Want "supertonic")) { Write-Host "supertonic: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\supertonic\Scripts\python.exe")) {
    # Pure-ONNX runtime; no torch dependency. ~25MB weights auto-downloaded
    # from HF (Supertone/supertonic) on first run.
    # Open-weight release is fixed-voice only; cloning lives in the hosted
    # Voice Builder / Supertone Play API.
    Invoke-Checked "uv venv supertonic" { uv venv venvs\supertonic --python 3.11 }
    Invoke-Checked "uv pip install supertonic" { uv pip install --python venvs\supertonic\Scripts\python.exe supertonic soundfile psutil }
    Write-Host "supertonic: ok (~99M ONNX, 31 langs, MIT code + OpenRAIL-M weights, CPU-only)" -ForegroundColor Green
} else {
    Write-Host "supertonic: already installed" -ForegroundColor Gray
}

Step "Fish Speech 1.5 (fishaudio, zero-shot cloning, 44.1kHz)"
if (-not (Want "fish")) { Write-Host "fish: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\fish\Scripts\python.exe")) {
    # Source clone of the v1.5.0 tag. [stable] extras are intentionally SKIPPED:
    # they pin torch<=2.4.1 which is incompatible with the RTX 5090 (Blackwell
    # sm_120), which needs cu128 / torch 2.7+. We install fish-speech with no
    # extras, hard-cap numpy<=1.26.4 (fish requirement), then reinstall torch cu128
    # LAST. The runner instantiates TTSInferenceEngine directly (NOT ModelManager,
    # which has an unconditional funasr import we want to avoid).
    Invoke-Checked "uv venv fish" { uv venv venvs\fish --python 3.10 }
    Invoke-Checked "clone fish-speech v1.5" { git clone --branch v1.5.0 https://github.com/fishaudio/fish-speech venvs\fish\src }
    Invoke-Checked "uv pip install fish-speech (no extras)" { uv pip install --python venvs\fish\Scripts\python.exe -e venvs\fish\src }
    Invoke-Checked "numpy<=1.26.4 (fish hard cap)" { uv pip install --python venvs\fish\Scripts\python.exe "numpy<=1.26.4" }
    Invoke-Checked "fish deps" { uv pip install --python venvs\fish\Scripts\python.exe soundfile }
    Invoke-Checked "torch cu128 for fish (LAST)" { uv pip install --python venvs\fish\Scripts\python.exe --reinstall torch torchaudio --index-url https://download.pytorch.org/whl/cu128 }
    Invoke-Checked "download fish-speech-1.5 weights" { uv run --python venvs\fish\Scripts\python.exe -- hf download fishaudio/fish-speech-1.5 --local-dir venvs\fish\src\checkpoints\fish-speech-1.5 }
    Write-Host "fish: ok" -ForegroundColor Green
} else { Write-Host "fish: already installed" -ForegroundColor Gray }

Step "Maya1 (maya-research, Apache 2.0, voice-description default voice, 24kHz, SNAC codec)"
if (-not (Want "maya1")) { Write-Host "maya1: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\maya1\Scripts\python.exe")) {
    # Default-voice model: no audio cloning. The voice is steered by a natural-
    # language description string; the runner uses a fixed DEFAULT_VOICE_DESC.
    # Llama-style causal LM emits flat SNAC codec tokens -> decoded by the
    # hubertsiuzdak/snac_24khz SNAC model (auto-downloads on first run alongside
    # the ~3B maya-research/maya1 weights). Windows/Linux use transformers+SNAC;
    # the Mac path uses MLX instead (see install.sh).
    Invoke-Checked "uv venv maya1" { uv venv venvs\maya1 --python 3.11 }
    Invoke-Checked "uv pip install maya1 deps" { uv pip install --python venvs\maya1\Scripts\python.exe "transformers>=4.50" snac soundfile numpy accelerate }
    Invoke-Checked "torch cu128 for maya1 (LAST)" { uv pip install --python venvs\maya1\Scripts\python.exe --reinstall torch torchaudio --index-url https://download.pytorch.org/whl/cu128 }
    Write-Host "maya1: ok" -ForegroundColor Green
} else { Write-Host "maya1: already installed" -ForegroundColor Gray }

Step "StyleTTS 2 (sidharthrajaram wrapper, MIT, LibriTTS, zero-shot cloning, 24kHz)"
if (-not (Want "styletts2")) { Write-Host "styletts2: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\styletts2\Scripts\python.exe")) {
    # The `styletts2` PyPI wrapper (sidharthrajaram) uses gruut for phonemization
    # (no espeak-ng needed) and auto-downloads LibriTTS weights from HF on the
    # first StyleTTS2() call. Its dep `monotonic_align` is a Cython package that
    # compiles via setuptools' automatic MSVC discovery — VS Build Tools' VC++
    # compiler must be installed (confirmed on this box).
    Invoke-Checked "uv venv styletts2" { uv venv venvs\styletts2 --python 3.11 }
    Invoke-Checked "uv pip install styletts2" { uv pip install --python venvs\styletts2\Scripts\python.exe styletts2 soundfile numpy }
    # torch cu128 LAST (Blackwell sm_120); styletts2 pulls a non-cu128 torch otherwise.
    Invoke-Checked "torch cu128 for styletts2 (LAST)" { uv pip install --python venvs\styletts2\Scripts\python.exe --reinstall torch torchaudio --index-url https://download.pytorch.org/whl/cu128 }
    Write-Host "styletts2: ok" -ForegroundColor Green
} else { Write-Host "styletts2: already installed" -ForegroundColor Gray }

Step "Zonos-v0.1 transformer (Zyphra, zero-shot cloning, 44.1kHz, espeakng-loader)"
if (-not (Want "zonos")) { Write-Host "zonos: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\zonos\Scripts\python.exe")) {
    # Transformer backbone only — do NOT install the `.[compile]` extras
    # (mamba-ssm/flash-attn are CUDA+Linux-only and unneeded for the transformer
    # variant). Zonos uses phonemizer -> espeak-ng; espeakng-loader bundles the
    # espeak-ng.dll + data so no system .msi install is required (the runner sets
    # PHONEMIZER_ESPEAK_LIBRARY/DATA from espeakng_loader before importing zonos).
    Invoke-Checked "uv venv zonos" { uv venv venvs\zonos --python 3.11 }
    Invoke-Checked "clone Zonos" { git clone https://github.com/Zyphra/Zonos venvs\zonos\src }
    Invoke-Checked "uv pip install zonos (transformer, no [compile])" { uv pip install --python venvs\zonos\Scripts\python.exe -e venvs\zonos\src soundfile numpy espeakng-loader }
    # cu128 wheels for Blackwell (RTX 5090, sm_120); zonos pulls a non-cu128 torch otherwise. LAST.
    Invoke-Checked "torch cu128 for zonos (LAST)" { uv pip install --python venvs\zonos\Scripts\python.exe --reinstall torch torchaudio --index-url https://download.pytorch.org/whl/cu128 }
    Write-Host "zonos: ok (espeak-ng bundled via espeakng-loader, no system install)" -ForegroundColor Green
} else { Write-Host "zonos: already installed" -ForegroundColor Gray }

Step "OpenVoice v2 (myshell-ai, MeloTTS base + tone-color converter, zero-shot cloning, 22.05kHz)"
if (-not (Want "openvoice")) { Write-Host "openvoice: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\openvoice\Scripts\python.exe")) {
    # OpenVoice v2 = MeloTTS (base TTS) + a ToneColorConverter (cloning). 3 in-process
    # steps wrapped as one runner call. Python 3.11 (NOT 3.12 - fugashi, pulled by
    # MeloTTS's Japanese path, has no prebuilt wheel for 3.12 and the source build needs
    # MeCab; on 3.11 fugashi+mecab-python3 install cleanly from wheels).
    #
    # We deliberately do NOT `pip install -e` OpenVoice's setup.py: it pins
    # faster-whisper==0.9.0 -> av==10.0.0 (fails to Cython-build on Windows) plus
    # numpy==1.22 / librosa==0.9.1 / gradio that fight the MeloTTS+torch stack. The
    # runner only needs ToneColorConverter (api.py), whose runtime deps come from
    # the MeloTTS install; it adds venvs\openvoice\src to sys.path and instantiates
    # the converter with the default watermark ON (wavmark IS required — the
    # enable_watermark=False path is broken upstream, see the wavmark note below),
    # and calls extract_se([ref]) directly (no faster-whisper VAD). So: clone the
    # repo for its source + checkpoints, but skip the editable install.
    #
    # MeloTTS English uses g2p_en (CMUdict + NLTK), NOT espeak — no espeakng-loader
    # needed. The runner pre-downloads the NLTK tagger/tokenizer tables g2p_en
    # fetches at runtime.
    Invoke-Checked "uv venv openvoice" { uv venv venvs\openvoice --python 3.11 }
    Invoke-Checked "clone OpenVoice (source + checkpoints only; not pip-installed)" { git clone --depth 1 https://github.com/myshell-ai/OpenVoice venvs\openvoice\src }
    Invoke-Checked "uv pip install MeloTTS (provides the runner's torch/numpy/soundfile/librosa)" { uv pip install --python venvs\openvoice\Scripts\python.exe "git+https://github.com/myshell-ai/MeloTTS.git" }
    # MeloTTS may pull both mecab-python3 and python-mecab-ko; they conflict at import.
    # Uninstall python-mecab-ko if it landed (harmless if absent).
    & uv pip uninstall --python venvs\openvoice\Scripts\python.exe python-mecab-ko 2>&1 | Out-Null
    # wavmark: the ToneColorConverter's audio watermarker (loaded in its __init__;
    # enable_watermark defaults True and the False path is broken upstream — it
    # forwards the kwarg to a base __init__ that rejects it). Watermark is inaudible.
    Invoke-Checked "openvoice deps" { uv pip install --python venvs\openvoice\Scripts\python.exe soundfile numpy wavmark }
    # unidic uses its OWN downloader (not pip) — fine inside a uv venv. ~1GB.
    Invoke-Checked "unidic dict (~1GB)" { uv run --python venvs\openvoice\Scripts\python.exe -- python -m unidic download }
    # torch cu128 LAST (Blackwell sm_120); MeloTTS pulls a non-cu128 torch otherwise.
    Invoke-Checked "torch cu128 for openvoice (LAST)" { uv pip install --python venvs\openvoice\Scripts\python.exe --reinstall torch torchaudio --index-url https://download.pytorch.org/whl/cu128 }
    # OpenVoiceV2 checkpoints (converter + base-speaker SEs) into src\checkpoints_v2.
    Invoke-Checked "download OpenVoiceV2 ckpts" { uv run --python venvs\openvoice\Scripts\python.exe -- hf download myshell-ai/OpenVoiceV2 --local-dir venvs\openvoice\src\checkpoints_v2 }
    Write-Host "openvoice: ok (zero-shot tone-color cloning, 22.05kHz; MeloTTS base + ToneColorConverter)" -ForegroundColor Green
} else { Write-Host "openvoice: already installed" -ForegroundColor Gray }

Step "Echo-TTS (Jordan Darefsky, DiT + Fish S1-DAC, 44.1k, cloning, CUDA-only)"
if (-not (Want "echo")) { Write-Host "echo: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\echo\Scripts\python.exe")) {
    # Source-clone install: inference.py/model.py/autoencoder.py are imported from
    # the cloned tree (no pip package). We DROP upstream's torchaudio + torchcodec —
    # the runner stubs both in sys.modules and reimplements load_audio via
    # soundfile + librosa; gradio (UI-only) is skipped too. librosa/scipy land via
    # the shared NAQ-deps step below.
    Invoke-Checked "uv venv echo" { uv venv venvs\echo --python 3.12 }
    if (-not (Test-Path "venvs\echo\src")) {
        Invoke-Checked "git clone echo-tts" { git clone --depth 1 https://github.com/jordandare/echo-tts venvs\echo\src }
    }
    Invoke-Checked "uv pip install echo-tts deps" { uv pip install --python venvs\echo\Scripts\python.exe huggingface-hub numpy safetensors einops soundfile }
    # torch cu128 LAST (Blackwell sm_120). Unlike Linux, PyPI's Windows torch is
    # CPU-only, so a normal resolution lands torch+cpu and the harness sees no CUDA.
    # Force the cu128 index as the sole source for torch.
    Invoke-Checked "torch cu128 for echo (LAST)" { uv pip install --python venvs\echo\Scripts\python.exe --reinstall-package torch "torch>=2.9.1" --index-url https://download.pytorch.org/whl/cu128 }
    Write-Host "echo: ok (echo-tts-base + fish-s1-dac-min weights auto-download from HF on first run; CUDA-only, bf16 DiT ~12GB)" -ForegroundColor Green
} else { Write-Host "echo: already installed" -ForegroundColor Gray }

Step "Breeze TTS 2 (RESONIA, BreezeBlue Research NC, 3.47B CSM-style + mimi, 24k, cloning, CUDA-only)"
if (-not (Want "breeze_tts2")) { Write-Host "breeze_tts2: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\breeze_tts2\Scripts\python.exe")) {
    # Source-clone install: models/ + breeze_infer/ are imported from the cloned tree.
    # NO vLLM and NO flash-attn -- upstream's optional fast path wants both, but the
    # eager path needs neither and flash_attn has no Windows wheel. The checkpoint
    # ships trust_remote_code modeling code, so transformers is pinned EXACTLY;
    # a free resolve loads the weights and then breaks inside generation.
    # qwen-tts is a pure-python wheel (Apache 2.0) and installs fine on Windows;
    # its `sox` import works without the SoX binary present.
    Invoke-Checked "uv venv breeze_tts2" { uv venv venvs\breeze_tts2 --python 3.11 }
    if (-not (Test-Path "venvs\breeze_tts2\src\breeze-tts")) {
        Invoke-Checked "git clone breeze-tts" { git clone https://github.com/breezeblue-ai/breeze-tts venvs\breeze_tts2\src\breeze-tts }
        Invoke-Checked "pin breeze-tts ca632ce" { git -C venvs\breeze_tts2\src\breeze-tts checkout ca632ce }
    }
    Invoke-Checked "uv pip install breeze-tts deps" { uv pip install --python venvs\breeze_tts2\Scripts\python.exe "transformers==4.57.3" "qwen-tts==0.1.1" huggingface-hub numpy safetensors soundfile librosa accelerate }
    # ~6.97 GB to a local dir (not the HF cache) -- the runner loads from this path.
    if (-not (Test-Path "venvs\breeze_tts2\src\Breeze-TTS-2\config.json")) {
        Invoke-Checked "download Breeze-TTS-2 weights" { venvs\breeze_tts2\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('BreezeBlue/Breeze-TTS-2', local_dir='venvs/breeze_tts2/src/Breeze-TTS-2')" }
    }
    # torch cu128 LAST (Blackwell sm_120); PyPI's Windows torch is CPU-only.
    # triton-windows is what the upstream --fast-all path would need; harmless here.
    Invoke-Checked "torch cu128 for breeze_tts2 (LAST)" { uv pip install --python venvs\breeze_tts2\Scripts\python.exe --reinstall-package torch "torch>=2.11.0" triton-windows --index-url https://download.pytorch.org/whl/cu128 }
    Write-Host "breeze_tts2: ok (CUDA-only, bf16; the runner rewrites the checkpoint's pinned flash_attention_2 to sdpa -- see runners/breeze_tts2_runner.py)" -ForegroundColor Green
} else { Write-Host "breeze_tts2: already installed" -ForegroundColor Gray }

Step "MiraTTS (Yatharth Sharma, MIT, 0.5B LLM-TTS + FastBiCodec, 48k, cloning, CUDA-only)"
if (-not (Want "miratts")) { Write-Host "miratts: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\miratts\Scripts\python.exe")) {
    # pip package (project name FastNeuTTS). Pulls lmdeploy (TurboMind engine) + the
    # author's git deps ncodec (FastBiCodec) + fastaudiosr (FlashSR 48k upsampler) +
    # onnxruntime-gpu. soundfile for wav write. omegaconf is needed by the codec but
    # under-declared upstream, so add it explicitly.
    Invoke-Checked "uv venv miratts" { uv venv venvs\miratts --python 3.12 }
    Invoke-Checked "uv pip install MiraTTS" { uv pip install --python venvs\miratts\Scripts\python.exe "git+https://github.com/ysharma3501/MiraTTS.git" soundfile omegaconf }
    # torch cu128 LAST (Blackwell sm_120). lmdeploy pins torch 2.10.0, and PyPI's Windows
    # torch is CPU-only — so pin the SAME 2.10.0 from the cu128 index (keeps the TurboMind
    # ABI match) for torch + torchvision + torchaudio. Verified: lmdeploy 0.13 TurboMind
    # runs sm120 kernels on the RTX 5090, so the 40-series GPU-support ceiling in lmdeploy's
    # docs is stale. The Linux-3090 (Ampere) needs no cu128 swap (PyPI Linux torch is CUDA).
    Invoke-Checked "torch cu128 for miratts (LAST)" { uv pip install --python venvs\miratts\Scripts\python.exe --reinstall-package torch --reinstall-package torchvision torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu128 }
    Write-Host "miratts: ok (YatharthS/MiraTTS + FastBiCodec + FlashSR weights auto-download from HF on first run; CUDA-only, lmdeploy TurboMind, ~1GB torch-allocator VRAM but TurboMind allocates more outside it)" -ForegroundColor Green
} else { Write-Host "miratts: already installed" -ForegroundColor Gray }

Step "OuteTTS 1.0 1B (edwko/OuteAI, CC-BY-NC-SA-4.0 + Llama-3.2, DAC, cloning + presets)"
if (-not (Want "outetts")) { Write-Host "outetts: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\outetts\Scripts\python.exe")) {
    # pip package. We drive the HF/transformers backend (no llama.cpp compile), so we
    # also need accelerate. The runner monkeypatches torchaudio.load/save -> soundfile to
    # dodge torchcodec (FFmpeg-8 box; same reason echo avoids it), so torchaudio just
    # needs to import. torchvision MUST match torch or transformers' lazy Llama import
    # dies on torchvision::nms — so reinstall the matched cu128 trio together.
    Invoke-Checked "uv venv outetts" { uv venv venvs\outetts --python 3.12 }
    Invoke-Checked "uv pip install outetts" { uv pip install --python venvs\outetts\Scripts\python.exe outetts soundfile accelerate }
    # torch+torchvision+torchaudio cu128 LAST (Blackwell sm_120; PyPI Windows torch is CPU-only).
    Invoke-Checked "torch trio cu128 for outetts (LAST)" { uv pip install --python venvs\outetts\Scripts\python.exe --reinstall-package torch --reinstall-package torchvision --reinstall-package torchaudio torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128 }
    Write-Host "outetts: ok (Llama-OuteTTS-1.0-1B + DAC weights auto-download from HF on first run; HF backend, 44.1k, both preset voices and wav cloning)" -ForegroundColor Green
} else { Write-Host "outetts: already installed" -ForegroundColor Gray }

Step "Parler-TTS Mini v1 (parler-tts, Apache-2.0, description-controlled, DAC 44.1k)"
if (-not (Want "parler")) { Write-Host "parler: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\parler\Scripts\python.exe")) {
    # git package (no PyPI release tracks the current model code). Pulls transformers +
    # descript-audio-codec + sentencepiece. accelerate for device_map. Then the cu128
    # torch trio LAST (Blackwell sm_120; PyPI Windows torch is CPU-only) — include
    # torchvision to keep transformers' lazy imports from tripping on a version skew.
    Invoke-Checked "uv venv parler" { uv venv venvs\parler --python 3.11 }
    Invoke-Checked "uv pip install parler-tts" { uv pip install --python venvs\parler\Scripts\python.exe "git+https://github.com/huggingface/parler-tts.git" soundfile accelerate }
    Invoke-Checked "torch trio cu128 for parler (LAST)" { uv pip install --python venvs\parler\Scripts\python.exe --reinstall-package torch --reinstall-package torchvision --reinstall-package torchaudio torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128 }
    Write-Host "parler: ok (parler-tts-mini-v1 weights auto-download from HF on first run; English, 44.1k, default-voice via text description)" -ForegroundColor Green
} else { Write-Host "parler: already installed" -ForegroundColor Gray }

Step "MeloTTS-English (myshell-ai, MIT, VITS predefined voice, 44.1k)"
if (-not (Want "melotts")) { Write-Host "melotts: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\melotts\Scripts\python.exe")) {
    # git package + `unidic download` (dictionary the tokenizer loads at import). melo
    # imports ALL language modules at `from melo.api import TTS` (incl. pyopenjtalk/mecab),
    # even for English-only use. Upstream punts Windows to Docker, but the native build
    # DID succeed on Win-5090 / py3.11 (prebuilt wheels) — if it ever walls on another box,
    # MeloTTS still has the Linux/Mac rigs and the Windows cell just shows a fail row.
    Invoke-Checked "uv venv melotts" { uv venv venvs\melotts --python 3.11 }
    Invoke-Checked "uv pip install melotts" { uv pip install --python venvs\melotts\Scripts\python.exe "git+https://github.com/myshell-ai/MeloTTS.git" soundfile }
    Invoke-Checked "unidic download for melotts" { & venvs\melotts\Scripts\python.exe -m unidic download }
    Invoke-Checked "torch trio cu128 for melotts (LAST)" { uv pip install --python venvs\melotts\Scripts\python.exe --reinstall-package torch --reinstall-package torchvision --reinstall-package torchaudio torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128 }
    Write-Host "melotts: ok (MeloTTS-English weights auto-download from HF on first run; EN-US speaker, 44.1k, predefined voice)" -ForegroundColor Green
} else { Write-Host "melotts: already installed" -ForegroundColor Gray }

Step "LFM2.5-Audio-1.5B (Liquid AI, LFM Open License v1.0, omni S2S -> TTS mode, predefined voices, 24k)"
if (-not (Want "lfm2_audio")) { Write-Host "lfm2_audio: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\lfm2_audio\Scripts\python.exe")) {
    # liquid-audio needs Python >=3.12 (NOT 3.11). Install the package (pulls librosa /
    # soundfile / numpy + a CPU torch), THEN swap in the cu128 torch+torchaudio LAST
    # (Blackwell sm_120; PyPI Windows torch is CPU-only). flash-attn intentionally skipped
    # on Windows (optional; torch-SDPA fallback). Single-process; benches the TTS mode only.
    Invoke-Checked "uv venv lfm2_audio" { uv venv venvs\lfm2_audio --python 3.12 }
    Invoke-Checked "uv pip install liquid-audio" { uv pip install --python venvs\lfm2_audio\Scripts\python.exe liquid-audio }
    Invoke-Checked "torch cu128 for lfm2_audio (LAST)" { uv pip install --python venvs\lfm2_audio\Scripts\python.exe --reinstall-package torch --reinstall-package torchaudio torch torchaudio --index-url https://download.pytorch.org/whl/cu128 }
    Write-Host "lfm2_audio: ok (LFM2.5-Audio-1.5B weights auto-download from HF on first run; English, 24k, 4 preset voices, no cloning)" -ForegroundColor Green
} else { Write-Host "lfm2_audio: already installed" -ForegroundColor Gray }

Step "LFM3-Audio-2B (Liquid AI, LFM Open License v1.0, omni audio -> TTS mode, female/male voices, 24k)"
if (-not (Want "lfm3_audio")) { Write-Host "lfm3_audio: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\lfm3_audio\Scripts\python.exe")) {
    # Stock transformers + trust_remote_code (no liquid-audio package, unlike lfm2_audio).
    # Pin transformers exactly: the remote modeling code targets the card's 5.20.2 floor.
    # cu128 torch+torchaudio LAST (PyPI Windows torch is CPU-only).
    Invoke-Checked "uv venv lfm3_audio" { uv venv venvs\lfm3_audio --python 3.12 }
    Invoke-Checked "uv pip install lfm3_audio deps" { uv pip install --python venvs\lfm3_audio\Scripts\python.exe "transformers==5.20.2" accelerate librosa soundfile }
    Invoke-Checked "torch cu128 for lfm3_audio (LAST)" { uv pip install --python venvs\lfm3_audio\Scripts\python.exe --reinstall-package torch --reinstall-package torchaudio torch torchaudio --index-url https://download.pytorch.org/whl/cu128 }
    Write-Host "lfm3_audio: ok (LFM3-Audio-2B weights, 4 GB, auto-download from HF on first run; en/fr/es benched, 24k, no cloning)" -ForegroundColor Green
} else { Write-Host "lfm3_audio: already installed" -ForegroundColor Gray }

# --- MioTTS — LINUX-ONLY here, intentionally no Windows stanza ---
# MioTTS is server-backed: a llama.cpp/Ollama LLM server (emits MioCodec tokens) + the
# MioTTS-Inference REST orchestrator (run_server.py). We run it on the Linux-3090 (reuses
# its existing llama.cpp); see install.sh's miotts stanza + docs/known-issues.md. The thin
# HTTP-client runner (runners/miotts_runner.py) is rig-agnostic. No Windows install here.

# --- Higgs Audio v3 TTS — LINUX-ONLY, intentionally no Windows stanza ---
# Higgs v3 is server-backed: its only inference path is a Docker container running
# `sgl-omni serve` (an HTTP server), driven by a thin client venv. That path is set up on
# the Linux rig only (see install.sh's higgs_v3 stanza + Docker prerequisite). There is no
# Windows install here by design — leave higgs_v3 out of this script.

# --- TontaubeV1.1-int4 - LINUX-ONLY, intentionally no Windows stanza ---
# Upstream (craitech/tontaube v1.1.0) states native Windows is not supported (WSL2 only);
# the row is benched on the Linux rig. See install.sh's tontaube stanza.

Step "DramaBox (Resemble AI, LTX-2 Community/NC, LTX-2.3 3.3B audio DiT, 48k, dialogue + cloning, CUDA-only)"
if (-not (Want "dramabox")) { Write-Host "dramabox: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\dramabox\Scripts\python.exe")) {
    # Source repo (no PyPI package): the runner imports `src.inference_server.TTSServer`
    # from the cloned tree (venvs\dramabox\src). requirements pins torch==2.8.0; on Windows
    # we satisfy that from the cu128 index FIRST (Blackwell sm_120; PyPI Windows torch is
    # CPU-only), then install the rest with the torch lines stripped so it isn't pulled
    # back to a CPU wheel. bitsandbytes (>=0.45) powers the 4-bit Gemma-3-12B text encoder
    # and DOES ship a working Windows wheel (0.49.2 verified on the 5090). The optional
    # RE-USE ref-denoise deps (mamba-ssm/causal-conv1d) are intentionally skipped — no
    # Windows wheels; denoise_ref defaults off. Weights (~16 GB: DiT + audio-components +
    # Gemma) auto-download from HF on first run.
    Invoke-Checked "uv venv dramabox" { uv venv venvs\dramabox --python 3.11 }
    if (-not (Test-Path "venvs\dramabox\src")) {
        Invoke-Checked "git clone DramaBox" { git clone --depth 1 https://github.com/resemble-ai/DramaBox venvs\dramabox\src }
    }
    Invoke-Checked "torch 2.8.0 cu128 for dramabox (FIRST)" { uv pip install --python venvs\dramabox\Scripts\python.exe torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128 }
    Get-Content venvs\dramabox\src\requirements.txt | Where-Object { $_ -notmatch '^\s*torch==' -and $_ -notmatch '^\s*torchaudio==' } | Set-Content venvs\dramabox\src\requirements.notorch.txt -Encoding utf8
    Invoke-Checked "uv pip install dramabox deps" { uv pip install --python venvs\dramabox\Scripts\python.exe -r venvs\dramabox\src\requirements.notorch.txt }
    Write-Host "dramabox: ok (LTX-2.3 audio DiT + audio-components + Gemma-3-12B-4bit auto-download from HF on first run; CUDA-only, 48k, ~18GB VRAM)" -ForegroundColor Green
} else { Write-Host "dramabox: already installed" -ForegroundColor Gray }

Step "ZONOS3-Small (Zyphra, Apache-2.0, 61B MoE / 3.9B active, experts in RAM, 44.1k, cloning, CUDA-only)"
if (-not (Want "zonos3_small")) { Write-Host "zonos3_small: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\zonos3_small\.install-complete")) {
    # transformers is pinned to a main commit: no release has zonos3_small yet. ~43 GB of weights;
    # 33 GB of system RAM is pinned (peak process RSS 36 GB on Windows) and VRAM peaks at ~18 GB.
    Invoke-Checked "uv venv zonos3_small" { uv venv venvs\zonos3_small --python 3.12 --allow-existing }
    Invoke-Checked "uv pip install zonos3_small deps" { uv pip install --python venvs\zonos3_small\Scripts\python.exe "transformers @ https://github.com/huggingface/transformers/archive/fe275240f1d891e3411c1d688cfeb14dab5f3a6e.zip" accelerate soundfile psutil numpy huggingface-hub jinja2 }
    Invoke-Checked "torch cu128 for zonos3_small (LAST)" { uv pip install --python venvs\zonos3_small\Scripts\python.exe --reinstall torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu128 }
    Invoke-Checked "zonos3_small weights" { venvs\zonos3_small\Scripts\python.exe scripts\fetch_zonos3_small.py models\zonos3_small }
    Set-Content "venvs\zonos3_small\.install-complete" "transformers fe27524 / weights 3920981" -Encoding utf8
    Write-Host "zonos3_small: ok (CUDA-only, 44.1k)" -ForegroundColor Green
} else { Write-Host "zonos3_small: already installed" -ForegroundColor Gray }

Step "Fish Audio Drama 3 via ComfyUI-Drama3 port (Fish research license, 35.9B MoE / 3B active, 44.1k, cloning, CUDA-only)"
if (-not (Want "drama3")) { Write-Host "drama3: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\drama3\Scripts\python.exe")) {
    # Third-party port (PedroMarinhoDev/ComfyUI-Drama3, GPL-3) — Fish ships Drama 3 only as
    # an SGLang-Omni server. The port's drama3/ package imports ComfyUI internals, so
    # ComfyUI is checked out INSIDE the venv and imported as a library (no server); the
    # pins and deps are applied below. Weights: explicit `hf download` calls (never one
    # `--include A B`, which silently skipped a checkpoint at exit 0 for AuK). FP8 file =
    # original release precision, 38.6 GB; peak ~71 GB system RAM + ~18 GB VRAM on the 5090.
    Invoke-Checked "uv venv drama3" { uv venv venvs\drama3 --python 3.12 }
    if (-not (Test-Path "venvs\drama3\ComfyUI")) {
        Invoke-Checked "git clone ComfyUI" { git clone https://github.com/comfyanonymous/ComfyUI venvs\drama3\ComfyUI }
        Invoke-Checked "git clone ComfyUI-Drama3" { git clone https://github.com/PedroMarinhoDev/ComfyUI-Drama3 venvs\drama3\ComfyUI\custom_nodes\ComfyUI-Drama3 }
    }
    # Codec from the port's repo (codec.pth is unchanged upstream).
    $rev = "9063c072019aa578895e51adb5489c6cd2c834b0"
    Invoke-Checked "drama3 codec" { hf download PedroMarinhoDev/Drama-3-ComfyUI drama3_codec.safetensors --revision $rev --local-dir models\drama3 }
} else { Write-Host "drama3: venv present" -ForegroundColor Gray }
# Pins, outside the venv guard so existing installs move too: port 8cb3c64 (2026-10-25: NVRTC
# expert kernels + CUDA-graph decode, ~4x faster; stall retry) on ComfyUI v0.42.5, the newest
# release before that commit. Both pinned: the runner's numbers describe exactly this code.
# Deps = ComfyUI's requirements minus torch, then cu128 torch LAST (Blackwell; PyPI Windows
# torch is CPU-only).
# Keyed on a stamp of the applied pins, not the port's HEAD: a fresh clone of the port's main
# can already sit at the pin while ComfyUI and the deps are still unset.
$drama3Port = "8cb3c64379d4988b9693cae9f3436b8fd54b22ad"
$drama3Stamp = "port=$drama3Port comfyui=v0.42.5 torch=2.11.0+cu128"
$drama3StampFile = "venvs\drama3\.drama3-pins"
if ((Want "drama3") -and (Test-Path "venvs\drama3\ComfyUI\custom_nodes\ComfyUI-Drama3") -and -not ((Test-Path $drama3StampFile) -and ((Get-Content $drama3StampFile -Raw).Trim() -eq $drama3Stamp))) {
    Invoke-Checked "ComfyUI v0.42.5" { git -C venvs\drama3\ComfyUI fetch -q --tags origin; git -C venvs\drama3\ComfyUI checkout -q v0.42.5 }
    Invoke-Checked "ComfyUI-Drama3 pin" { git -C venvs\drama3\ComfyUI\custom_nodes\ComfyUI-Drama3 fetch -q origin; git -C venvs\drama3\ComfyUI\custom_nodes\ComfyUI-Drama3 checkout -q $drama3Port }
    Get-Content venvs\drama3\ComfyUI\requirements.txt | Where-Object { $_ -notmatch '^\s*(torch|torchvision|torchsde)\s*$' } | Set-Content venvs\drama3\req-notorch.txt -Encoding utf8
    Invoke-Checked "uv pip install drama3 deps" { uv pip install --python venvs\drama3\Scripts\python.exe -r venvs\drama3\req-notorch.txt torchsde soundfile }
    Invoke-Checked "torch cu128 for drama3 (LAST)" { uv pip install --python venvs\drama3\Scripts\python.exe --reinstall torch==2.11.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128 }
    Set-Content $drama3StampFile $drama3Stamp -Encoding utf8
    Write-Host "drama3: ok (port 8cb3c64 on ComfyUI v0.42.5; CUDA-only, 44.1k)" -ForegroundColor Green
}
# LM weights, outside the venv guard so pre-2026-10-29 installs pick them up too: Fish @
# 78e5ab7 (2026-10-29 re-upload; Pedro's 9063c07 file is the ORIGINAL upload), repacked with
# the port's own converter (lossless FP8 copy). Shards are a full snapshot dir (no --include
# list), deletable after the repack; the repack holds ~40 GB in RAM.
if ((Want "drama3") -and (Test-Path "venvs\drama3\Scripts\python.exe") -and -not (Test-Path "models\drama3\drama3_fp8experts_bf16_78e5ab7.safetensors")) {
    Invoke-Checked "drama3 Fish weights @ 78e5ab7 (39.6 GB)" { hf download fishaudio/drama-3 --revision 78e5ab79e49aa9a25abe8799eff2c4d73a1c3216 --local-dir models\drama3-original-78e5ab7 }
    Invoke-Checked "drama3 FP8 repack" { venvs\drama3\Scripts\python.exe scripts\drama3_convert.py models\drama3-original-78e5ab7 models\drama3\drama3_fp8experts_bf16_78e5ab7.safetensors }
}

# dots.tts is LINUX-ONLY — see install.sh. The Windows install never worked
# (torch cu128 + the editable dots_tts build), so there's no install.ps1 stanza.

Step "Miso TTS 8B (Miso Labs, modified-MIT, Sesame-CSM arch 8.2B, 24k Mimi, cloning, CUDA-only)"
if (-not (Want "miso")) { Write-Host "miso: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\miso\Scripts\python.exe")) {
    # Source-clone import: generator.py/models.py are flat modules imported from the
    # tree (the runner adds venvs/miso/src to sys.path). Deliberately NOT pip-installed —
    # upstream pins torch==2.4.0 (pre-Blackwell), but the code runs on torchtune 0.6.1 +
    # moshi 0.2.2 + current transformers, so resolve those freely and swap in cu128 torch
    # LAST (2.7.1 = the cu128 build closest to torchtune 0.6.1's supported range).
    # silentcipher (watermarking) is intentionally NOT installed — the runner stubs it.
    Invoke-Checked "uv venv miso" { uv venv venvs\miso --python 3.12 }
    if (-not (Test-Path "venvs\miso\src")) {
        Invoke-Checked "git clone MisoTTS" { git clone --depth 1 https://github.com/MisoLabsAI/MisoTTS venvs\miso\src }
    }
    Invoke-Checked "uv pip install miso deps" { uv pip install --python venvs\miso\Scripts\python.exe transformers tokenizers huggingface_hub "moshi==0.2.2" torchtune torchao safetensors soundfile numpy sentencepiece }
    Invoke-Checked "torch cu128 for miso (LAST)" { uv pip install --python venvs\miso\Scripts\python.exe --reinstall-package torch --reinstall-package torchaudio torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128 }
    Write-Host "miso: ok (MisoLabs/MisoTTS ~33GB fp32 safetensors + kyutai Mimi + unsloth/Llama-3.2-1B tokenizer auto-download from HF on first run; CUDA-only, bf16 ~16GB VRAM, 24k)" -ForegroundColor Green
} else { Write-Host "miso: already installed" -ForegroundColor Gray }

# --- LongCat-AudioDiT (Meituan, MIT, Wav-VAE+DiT diffusion, 1B/3.5B, ZH+EN, cloning, CUDA-only) ---
Step "LongCat-AudioDiT (Meituan, MIT, Wav-VAE+DiT diffusion, 1B/3.5B, ZH+EN, cloning, CUDA-only)"
if (-not (Want "longcat")) { Write-Host "longcat: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\longcat\Scripts\python.exe")) {
    # Source-clone import: inference.py is NOT a pip package; the runner adds
    # venvs/longcat/src to sys.path and `import audiodit` auto-registers the model
    # with transformers (>=5.3). Deps are upstream's requirements.txt; unlike Linux
    # (where the free PyPI torch is CUDA-enabled), Windows PyPI torch is CPU-only, so
    # reinstall cu128 torch LAST for Blackwell (RTX 5090, sm_120).
    Invoke-Checked "uv venv longcat" { uv venv venvs\longcat --python 3.12 }
    if (-not (Test-Path "venvs\longcat\src")) {
        Invoke-Checked "git clone LongCat-AudioDiT" { git clone --depth 1 https://github.com/meituan-longcat/LongCat-AudioDiT venvs\longcat\src }
    }
    Invoke-Checked "uv pip install longcat deps" { uv pip install --python venvs\longcat\Scripts\python.exe -r venvs\longcat\src\requirements.txt }
    Invoke-Checked "torch cu128 for longcat (LAST)" { uv pip install --python venvs\longcat\Scripts\python.exe --reinstall torch torchaudio --index-url https://download.pytorch.org/whl/cu128 }
    Write-Host "longcat: ok (meituan-longcat/LongCat-AudioDiT-1B + -3.5B weights + google/umt5-base tokenizer auto-download from HF on first run; CUDA-only, DiT + fp16 Wav-VAE, 24k; --variant 1b|3.5b)" -ForegroundColor Green
} else { Write-Host "longcat: already installed" -ForegroundColor Gray }

# --- FireRedTTS3 (Base, CUDA-only) ---
Step "FireRedTTS3 (Base, CUDA-only)"
if (-not (Want "firered3")) { Write-Host "firered3: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\firered3\Scripts\python.exe")) {
    Invoke-Checked "uv venv firered3" { uv venv venvs\firered3 --python 3.11 }
    # Upstream ships no tags, so pin the commit these rows were measured on.
    if (-not (Test-Path "venvs\firered3\src")) {
        Invoke-Checked "git clone FireRedTTS3" { git clone https://github.com/FireRedTeam/FireRedTTS3 venvs\firered3\src }
        Invoke-Checked "pin FireRedTTS3 commit" { git -C venvs\firered3\src checkout 7a1f3a7282ff184cc1c7f070556baaf5f08b5216 }
    }
    # Mirror requirements.txt; use the community fasttext wheel on Windows,
    # following the triton-windows precedent instead of requiring a compiler.
    Invoke-Checked "uv pip install firered3 deps" { uv pip install --python venvs\firered3\Scripts\python.exe torch==2.8.0 torchaudio==2.8.0 torchcodec==0.7.0 transformers==5.6.2 einops==0.8.2 dotenv regex wetext fasttext-wheel faster-whisper huggingface_hub }
    # Hard runtime requirement: upstream hardcodes flash_attention_2. Use the
    # release wheel matching this venv's interpreter, never the PyPI source build.
    Invoke-Checked "detect firered3 Python wheel tag" { $script:firered3PyTag = & "venvs\firered3\Scripts\python.exe" -c "import sys; print(f'cp{sys.version_info.major}{sys.version_info.minor}')" }
    if ($firered3PyTag -notin @('cp310', 'cp311', 'cp312', 'cp313')) { throw "Unsupported FireRedTTS3 flash-attn Python tag: $firered3PyTag" }
    Invoke-Checked "flash-attn 2.8.3 Windows wheel" {
        uv pip install --python venvs\firered3\Scripts\python.exe `
            "https://github.com/kingbri1/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu128torch2.8.0cxx11abiFALSE-${firered3PyTag}-${firered3PyTag}-win_amd64.whl"
    }
    # cu128 torch LAST: force replacement of PyPI's Windows CPU wheels.
    Invoke-Checked "torch cu128 for firered3 (LAST)" { uv pip install --python venvs\firered3\Scripts\python.exe --reinstall-package torch --reinstall-package torchaudio torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128 }
    # Base only: deliberately omit the 8.5 GB fireredtts3_instruct checkpoint.
    # NOT `hf download ... --include A B C`: argparse takes B and C as positional
    # FILENAMES, drops --include with only a UserWarning, exits 0, and the base model
    # never lands (hit for real 2026-09-15 — 3.6 GB of 12 GB, no error). The Python API
    # takes the patterns unambiguously, and uses the venv's own huggingface_hub.
    Invoke-Checked "download firered3 weights" { & "venvs\firered3\Scripts\python.exe" -c "from huggingface_hub import snapshot_download; snapshot_download('FireRedTeam/FireRedTTS3', revision='dcf1bdcd1b8b25b382fa84c3e34eb82e3054a610', allow_patterns=['fireredtts3_base/*','redae/*','campp/*','text_tokenizer/*'], local_dir=r'venvs\firered3\src\checkpoints')" }
    Write-Host "firered3: ok" -ForegroundColor Green
} else {
    Write-Host "firered3: already installed" -ForegroundColor Gray
}

# --- Tencent AuK (Base + Flash share this venv) ---
Step "Tencent AuK (Base + Flash share this venv)"
if (-not (Want "auk")) { Write-Host "auk: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\auk\Scripts\python.exe")) {
    Invoke-Checked "uv venv auk" { uv venv venvs\auk --python 3.11 }
    # No tags upstream and main moves fast (24 commits, last 2026-09-15) — pin the commit.
    if (-not (Test-Path "venvs\auk\src")) {
        Invoke-Checked "git clone AuK" { git clone https://github.com/Tencent-Hunyuan/AuK venvs\auk\src }
        # Pinned past upstream PR #19 (merged 2026-09-16): the old pin upcast the bf16 Qwen
        # encoder to fp32, costing 7.5 GiB. See docs/known-issues.md.
        Invoke-Checked "pin AuK commit" { git -C venvs\auk\src checkout 871bf3d4635c5ca0ecb6b85f3c4e29c4682a88c7 }
    }
    # Core inference only, no extras. attn_backend="torch": no flash-attn.
    Invoke-Checked "uv pip install auk" { uv pip install --python venvs\auk\Scripts\python.exe -e venvs\auk\src huggingface_hub }
    # pyproject.toml requires torch>=2.7,<2.8. cu128 torch LAST, as for miso.
    Invoke-Checked "torch cu128 for auk (LAST)" { uv pip install --python venvs\auk\Scripts\python.exe --reinstall-package torch --reinstall-package torchaudio torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128 }
    # snapshot_download, not `uv run -- hf`: the latter resolves `hf` from the system
    # interpreter and leaves a stray .venv + uv.lock in the repo root.
    Invoke-Checked "download AuK weights" { & "venvs\auk\Scripts\python.exe" -c "from huggingface_hub import snapshot_download; snapshot_download('tencent/AuK', revision='790742b71a4430120daf2b2099192abae449eb9f', local_dir=r'venvs\auk\src\ckpts\AuK')" }
    Invoke-Checked "download AuK-Flash weights" { & "venvs\auk\Scripts\python.exe" -c "from huggingface_hub import snapshot_download; snapshot_download('tencent/AuK-Flash', revision='575b92f0895f75180bf2cbd35f2e176c5732b8ed', local_dir=r'venvs\auk\src\ckpts\AuK-Flash')" }
    # Mandatory text encoder. Licence is `qwen-research` (non-commercial) — it, not AuK's
    # MIT, is what the board's licence cell must report for the auk rows.
    Invoke-Checked "download AuK text encoder" { & "venvs\auk\Scripts\python.exe" -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-Omni-3B', revision='f75b40e3da2003cdd6e1829b1f420ca70797c34e', local_dir=r'venvs\auk\src\ckpts\Qwen2.5-Omni-3B')" }
    Write-Host "auk: ok" -ForegroundColor Green
} else {
    Write-Host "auk: already installed" -ForegroundColor Gray
}

# --- scoring: objective metrics (UTMOS + WER + SIM) ---------------------------
# Central scorer venv. SIM's UniSpeech-SAT stack (s3prl/fairseq) may fail on
# Windows MSVC; if so, score on Linux (scoring is central). UTMOS+WER work here.
Step "scoring: objective metrics (UTMOS + WER + SIM)"
if (-not (Want "scoring")) { Write-Host "scoring: skipped (not in install filter)" -ForegroundColor DarkGray
} elseif (-not (Test-Path "venvs\scoring\Scripts\python.exe")) {
    Invoke-Checked "uv venv scoring" { uv venv venvs\scoring --python 3.11 }
    Invoke-Checked "uv pip install scoring deps" {
        # transformers is PINNED: scoring/wer.py runs Whisper-large-v3 through it, and
        # every WER value in scoring/scores.csv is ranked against every other. An
        # unpinned install gives each rig whatever version was current the day its venv
        # was built, so two machines can silently score the same board on different
        # decoders. 5.10.2 is what Linux-3090 (the canonical scoring rig) holds.
        uv pip install --python venvs\scoring\Scripts\python.exe `
            torch torchaudio librosa soundfile numpy `
            "transformers==5.10.2" jiwer speechmos pytest
    }
    if (-not (Test-Path "scoring\thirdparty\UniSpeech")) {
        Invoke-Checked "git clone UniSpeech" { git clone https://github.com/microsoft/UniSpeech scoring\thirdparty\UniSpeech }
    }
    & uv pip install --python venvs\scoring\Scripts\python.exe s3prl fairseq
    if ($LASTEXITCODE -ne 0) {
        Write-Host "WARN: s3prl/fairseq failed on Windows — SIM is Linux-only; UTMOS+WER still work." -ForegroundColor Yellow
    }
    Write-Host "scoring: ok" -ForegroundColor Green
} else {
    Write-Host "scoring: already installed" -ForegroundColor Gray
}
if (-not (Test-Path "scoring\checkpoints\wavlm_large_finetune.pth")) {
    Write-Host "NOTE: SIM checkpoint missing. Download wavlm_large_finetune.pth into" -ForegroundColor Yellow
    Write-Host "      scoring\checkpoints\ (see https://github.com/BytedanceSpeech/seed-tts-eval)." -ForegroundColor Yellow
}

Step "psutil in every venv (for bench memory tracking)"
# Bench reports include peak CPU RSS via psutil. The runner falls back to
# `None` if psutil is missing, so this is best-effort — but cheap to install.
Get-ChildItem venvs -Directory | Where-Object { Want $_.Name } | ForEach-Object {
    $py = Join-Path $_.FullName "Scripts\python.exe"
    if (Test-Path $py) {
        & uv pip install --python $py psutil --quiet 2>&1 | Out-Null
    }
}
Write-Host "psutil: ensured in all venvs" -ForegroundColor Green

Step "NAQ deps in every venv (librosa + scipy for naq scoring)"
# NAQ scoring runs after every wav is written. Pure-acoustic;
# librosa + scipy are all that's needed. A learned-MOS predictor was considered
# and dropped — install portability across heterogeneous venvs wasn't workable.
Get-ChildItem venvs -Directory | Where-Object { Want $_.Name } | ForEach-Object {
    $py = Join-Path $_.FullName "Scripts\python.exe"
    if (Test-Path $py) {
        & uv pip install --python $py librosa scipy --quiet 2>&1 | Out-Null
    }
}
Write-Host "naq deps: ensured in all venvs" -ForegroundColor Green

Write-Host "`nDone. Run: python bench.py" -ForegroundColor Green
