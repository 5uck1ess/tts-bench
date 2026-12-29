# Models

Every local model in the bench. The [Capabilities page](https://5uck1ess.github.io/tts-bench/capabilities.html) has the same data with filters and sorting. Hosted APIs are listed in [hosted.md](hosted.md).

## Models tracked (111)

#### Predefined voices

| Model | Params | Released | Predefined | Cloning | Multilingual | SR | Expressive | License |
|---|---|---|---|---|---|---|---|---|
| [Audio8 TTS 0.6B (compiled)](https://huggingface.co/scrappylabsai/audio8-tts-fastpath) | 601M | Aug 2026 | ✓ | ✓ | ✓ (11) | 44.1k | — | Apache 2.0 |
| [Audio8 TTS Preview 0.1B](https://huggingface.co/Audio8/Audio8-TTS-Preview-0.1b) | 170M | Aug 2026 | ✓ | ✓ | ✓ (11) | 44.1k | — | Audio8 Community v1.0 |
| [Audio8 TTS Preview 0.6B](https://huggingface.co/Audio8/Audio8-TTS-Preview-0.6b) | 601M | Jul 2026 | ✓ | ✓ | ✓ (11) | 44.1k | — | Apache 2.0 |
| [Audio8 TTS Realistic 0.6B](https://huggingface.co/Edge0/Audio8-TTS-Realistic-0.6b) | 601M | Oct 2026 | ✓ | ✓ | ✓ (23) | 44.1k | — | Apache 2.0 |
| [AuroraTTS-100K](https://huggingface.co/AuroraAI-Research/AuroraTTS-100K) | 95.6K | Oct 2026 | ✓ (1) | — | — (en) | 22.05k | 2 knobs | Apache 2.0 |
| [Chotu-TTS v0.3](https://huggingface.co/KingNish/Chotu-TTS-v0.3) | 806K | Nov 2026 | ✓ (8) | — | — (en) | 24k | — | Apache 2.0 |
| [Flock Speech Goldfinch](https://huggingface.co/flockspeech/goldfinch) | 24.9M (11.4M acoustic + 13.5M Vocos) | Nov 2026 | ✓ (1) | — | — (en) | 24k | tags | Apache 2.0 (Vocos MIT) |
| [Flock Speech Junco](https://huggingface.co/flockspeech/junco) | 24.9M (11.4M acoustic + 13.5M Vocos) | Nov 2026 | ✓ (1) | — | — (en) | 24k | knob | Apache 2.0 (Vocos MIT) |
| [Hojo-TTS-Light 40M](https://huggingface.co/HojoAI/Hojo-TTS-Light-40M) | 84.5M (40.4M LM + 13.3M fine + 30.8M decoder) | Aug 2026 | ✓ (15) | — | ✓ (zh+en) | 24k | — | Apache 2.0 |
| [Inflect-Micro v2](https://huggingface.co/owensong/Inflect-Micro-v2) | 9.36M | Jul 2026 | ✓ (1) | — | — (en) | 24k | 2 knobs | Apache 2.0 |
| [Inflect-Nano v2](https://huggingface.co/owensong/Inflect-Nano-v2) | 3.96M | Jul 2026 | ✓ (1) | — | — (en) | 24k | 2 knobs | Apache 2.0 |
| [KittenTTS 2](https://huggingface.co/KittenML/kitten-tts-2) | 1.7B | Sep 2026 | ✓ | ✓ | ✓ (16) | 24k | tags | Stellon Labs Community |
| [KittenTTS 2 (C++ CPU)](https://github.com/KittenML/kitten-tts-2-cpp) | 1.7B | Sep 2026 | ✓ | — | ✓ (16) | 24k | tags | Stellon Labs Community |
| [KittenTTS Nano 0.1](https://huggingface.co/KittenML/kitten-tts-nano-0.1) | <100M | Aug 2025 | ✓ | — | — | 24k | — | Apache 2.0 |
| [KittenTTS Nano 0.8](https://huggingface.co/KittenML/kitten-tts-nano-0.8) | 15M | Feb 2026 | ✓ | — | — | 24k | — | Apache 2.0 |
| [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M) | 82M | Dec 2024 | ✓ | — | ✓ | 24k | — | Apache 2.0 |
| [Kokoro-Turbo](https://huggingface.co/kirillvh/Kokoro-Turbo) | 79.8M (62.1M Kokoro + 17.7M complex vocoder) | Nov 2026 | ✓ | — | — (en) | 24k | — | Apache 2.0 |
| [LFM2.5-Audio 1.5B](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B) | 1.5B | Dec 2025 | ✓ (4) | — | — (en) | 24k | — | LFM Open v1.0 |
| [LFM3-Audio 2B](https://huggingface.co/LiquidAI/LFM3-Audio-2B) | 2.0B | Oct 2026 | ✓ (2) | — | ✓ (18) | 24k | — | LFM Open v1.0 |
| [LinnetTTS](https://huggingface.co/VoxRT/linnet-en-35m) | 41.4M (31.5M LM + 9.9M decoder) | Nov 2026 | ✓ (2) | — | — (en) | 24k | — | Apache 2.0 code / Linnet Weights License |
| [LuxTTS](https://github.com/ysharma3501/LuxTTS) | 123M | Jan 2026 | ✓ | — | — | 22.05k | — | MIT |
| [Magpie-TTS](https://huggingface.co/nvidia/magpie_tts_multilingual_357m) | 357M | Dec 2025 | ✓ | — | ✓ (9) | 22.05k | emotion voices\* | NVIDIA OML |
| [Maya1](https://huggingface.co/maya-research/maya1) | 3B | Oct 2025 | ✓ (voice desc) | — | — | 24k | tags + desc | Apache 2.0 |
| [MeloTTS](https://huggingface.co/myshell-ai/MeloTTS-English) | ~52M | Feb 2024 | ✓ | — | ✓ (4) | **44.1k** | — | MIT |
| [Ming-3.0-TTS 0.5B](https://huggingface.co/inclusionAI/Ming-3.0-tts-0.5B) | 1.48B | Oct 2026 | ✓ (100+) | ✓ | ✓ (7) | 44.1k | tags + desc | MIT |
| [Ming-3.0-TTS tiny](https://huggingface.co/inclusionAI/Ming-3.0-tts-tiny) | 8.98B (MoE, 1.3B active) | Oct 2026 | ✓ (100+) | ✓ | ✓ (7) | 44.1k | tags + desc | MIT |
| [NeuTTS Mini 1](https://huggingface.co/neuphonic/neutts-mini-1) | 86.6M (37.0M LM + 10.7M dec + 38.9M enc) | Dec 2026 | ✓ (22) | ✓ | ✓ (9) | 24k | — | NeuTTS Open License 1.1 |
| [Orpheus TTS](https://huggingface.co/canopylabs/orpheus-3b-0.1-ft) | 3B | Mar 2025 | ✓ (8) | — | — (en) | 24k | tags | Apache 2.0 |
| [OuteTTS 1.0 1B](https://huggingface.co/OuteAI/Llama-OuteTTS-1.0-1B) | ~1B | Apr 2025 | ✓ | ✓ | ✓ (12) | 44.1k | — | CC-BY-NC-SA 4.0 + Llama 3.2 |
| [Paradee-8M v1.3](https://huggingface.co/sahilmahendrakar/Paradee-8M-v1.3) | 7.88M (4.23M text + 3.65M decoder) | Nov 2026 | ✓ (8) | — | ✓ (4) | 24k | knob | Apache 2.0 |
| [Parler-TTS Mini v1](https://huggingface.co/parler-tts/parler-tts-mini-v1) | 878M | Jun 2024 | ✓ (voice desc) | — | — | **44.1k** | desc\* | Apache 2.0 |
| [Phonon 31m](https://huggingface.co/gradium/phonon-31m-en) | 41.1M (30.8M LM + Mimi) | Oct 2026 | ✓ (1) | — | — (en) | 24k | knob | Apache 2.0 |
| [Phonon 40m](https://huggingface.co/gradium/phonon-40m-en) | 50.5M (40.2M LM + Mimi) | Oct 2026 | ✓ (1) | — | ✓ (5) | 24k | knob | CC BY-NC 4.0 |
| [Piper](https://github.com/OHF-Voice/piper1-gpl) | ~15M | Jan 2023 | ✓ | — | ✓ | 22.05k | — | GPL-3.0 |
| [PiVo-1.4M](https://huggingface.co/empero-ai/PiVo-1.4M) | 1.40M (585K acoustic + 817K vocoder) | Nov 2026 | ✓ (2) | — | — (en) | 16k | knob | Apache 2.0 + BSD (vocoder) |
| [Pocket-TTS 18M](https://github.com/kyutai-labs/pocket-tts) | 27.9M (15.6M LM + 2.6M dec + 9.7M enc) | Oct 2026 | ✓ (27) | ✓ | — (en) | 24k | — | MIT code / CC-BY-4.0 weights |
| [Qwen3-TTS 0.6B CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice) | 0.6B | Jan 2026 | ✓ (9) | — | ✓ (10) | 24k | — | Apache 2.0 |
| [Reverb-TTS](https://huggingface.co/software-mansion/Reverb-TTS) | 297M | Nov 2026 | ✓ (16) | ✓ | ✓ (7) | 24k | — | Apache 2.0 code / CC-BY-NC 4.0 weights |
| [ribt](https://huggingface.co/municipal-robotics/ribt) | 54M (18.65M acoustic + 21.88M flow + 13.5M vocoder) | Nov 2026 | ✓ (1) | ✓ | — (en) | 24k | — | MIT |
| [sanoTTS Amy](https://huggingface.co/ampixa/sanoTTS) | 1.46M | Jul 2026 | ✓ (1) | — | — (en) | 22.05k | knob | GPL-3.0 |
| [sanoTTS Heart-Nano](https://huggingface.co/ampixa/sanoTTS) | 294K | Sep 2026 | ✓ (1) | — | — (en) | 24k | knob | GPL-3.0 |
| [Scylla's Band](https://huggingface.co/spybyscript/scyllasband) | ~131M | Nov 2026 | ✓ (14) | — | ✓ (6) | 24k | 3 knobs | Apache 2.0 |
| [Soprano 1.1 80M](https://huggingface.co/ekwek/Soprano-1.1-80M) | 80M | Jan 2026 | ✓ | — | — | 32k | — | Apache 2.0 |
| [SteerTTS](https://huggingface.co/WhissleAI/steer-tts) | 40.8M | Oct 2026 | ✓ (2,825) | ✓ | — (en) | 24k | 12 knobs + tags | MIT code / CC-BY-NC 4.0 weights |
| [SteerTTS (no refiner)](https://huggingface.co/WhissleAI/steer-tts) | 23.1M | Oct 2026 | ✓ (2,825) | ✓ | — (en) | 24k | 12 knobs + tags | MIT code / CC-BY-NC 4.0 weights |
| [Supertonic 3](https://huggingface.co/Supertone/supertonic-3) | 99M | May 2026 | ✓ | — | ✓ (31) | 24k | tags | MIT + OpenRAIL-M |
| [SupraTTS 0.1 Beta](https://huggingface.co/SupraLabs/SupraTTS-0.1-Beta) | 43.5M | Sep 2026 | ✓ (1) | — | — (en) | 22.05k | 3 knobs | MIT |
| [tiny-voca](https://huggingface.co/n4ze3m/tiny-voca) | 4.5M | Nov 2026 | ✓ (2) | — | — (en) | 24k | 3 knobs | Apache 2.0 |
| [TontaubeV1.1 (int4)](https://huggingface.co/TontaubeAI/TontaubeV1.1-int4) | 2.90B (4 predictors; GPTQ int4) | Nov 2026 | ✓ (46) | ✓ | ✓ (7) | **48k** | 5 knobs + style | Tontaube Community 1.0 (free < €200K revenue) |
| [Underdog Woof](https://huggingface.co/ConwayResearch/Underdog-Woof) | 38.2M (23.0M LM + 15.3M decoder) | Nov 2026 | ✓ (2) | — | — (en) | 24k | — | Underdog Non-Commercial 1.0 |
| [Vaniq-Edge](https://huggingface.co/Abiray/Vaniq-Edge) | 8.91M | Aug 2026 | ✓ (1) | — | — (en) | 24k | knob | MIT |
| [VelvetVoice Small](https://huggingface.co/YatharthS/VelvetVoice) | 42.0M (27.9M Pocket-18M + 14.1M LavaSR) | Nov 2026 | ✓ (27) | ✓ | — (en) | **48k** | desc + knob\* | Apache 2.0 code / CC-BY-4.0 weights |
| [VibeVoice Realtime 0.5B](https://huggingface.co/microsoft/VibeVoice-Realtime-0.5B) | 0.5B | Dec 2025 | ✓ | — | — | 24k | — | MIT |
| [Voxtral 4B TTS](https://huggingface.co/mistralai/Voxtral-4B-TTS-2603) | 4B | Nov 2025 | ✓ (20) | ✓ | ✓ | 24k | — | CC-BY-NC 4.0 |
| [ZONOS3-Mini (ggml Q4)](https://huggingface.co/Zyphra/ZONOS3-Mini) | 800M (MoE, ~100M active; Q4/Q8 GGUF) | Nov 2026 | ✓ (27) | ✓ | ✓ | **44.1k** | steer + 3 knobs | Apache 2.0 |

#### Zero-shot cloning

| Model | Params | Released | Predefined | Cloning | Multilingual | SR | Expressive | License |
|---|---|---|---|---|---|---|---|---|
| [AuK](https://huggingface.co/tencent/AuK) | 1.53B | Sep 2026 | — | ✓ | ✓ | 24k | — | MIT code / Qwen Research (NC) encoder |
| [AuK-Flash](https://huggingface.co/tencent/AuK-Flash) | 1.53B | Sep 2026 | — | ✓ | ✓ | 24k | — | MIT code / Qwen Research (NC) encoder |
| [Breeze TTS 2](https://huggingface.co/BreezeBlue/Breeze-TTS-2) | 3.47B | Aug 2026 | — | ✓ | ✓ (zh+en) | 24k | tags + desc | BreezeBlue Research (NC) |
| [ChatterBox](https://huggingface.co/ResembleAI/chatterbox) | 1.2B | Apr 2025 | — | ✓ | — | 24k | knob | MIT |
| [ChatterBox Turbo](https://huggingface.co/ResembleAI/chatterbox-turbo) | 744M | Dec 2025 | — | ✓ | — | 24k | tags\* | MIT |
| [Coqui XTTS-v2](https://huggingface.co/coqui/XTTS-v2) | 750M | Oct 2023 | — | ✓ | ✓ (17) | 24k | — | CPML (non-commercial) |
| [CosyVoice 3 0.5B](https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512) | 0.5B | Dec 2025 | — | ✓ | ✓ | 24k | desc | Apache 2.0 |
| [Dia 1.6B-0626](https://huggingface.co/nari-labs/Dia-1.6B-0626) | 1.6B | Jun 2025 | — | ✓ | — | 44.1k | tags | Apache 2.0 |
| [dots.tts (soar)](https://huggingface.co/rednote-hilab/dots.tts-soar) | 2B | Jun 2026 | — | ✓ | ✓ (24) | **48k** | — | Apache 2.0 |
| [DramaBox](https://github.com/resemble-ai/DramaBox) | 3.3B | Apr 2026 | — | ✓ | — (en) | **48k** | desc | LTX-2 Community (NC) |
| [Echo-TTS](https://huggingface.co/jordand/echo-tts-base) | ~2.8B | Dec 2025 | — | ✓ | — | **44.1k** | tags | CC-BY-NC-SA 4.0 |
| [F5-TTS v1](https://huggingface.co/SWivid/F5-TTS) | 330M | Oct 2024 | — | ✓ | ✓ (zh+en) | 24k | — | CC-BY-NC |
| [FireRedTTS3](https://huggingface.co/FireRedTeam/FireRedTTS3) | 2.12B | Aug 2026 | — | ✓ | ✓ (24) | 24k | — | Apache 2.0 |
| [Fish Audio Drama 3 (ComfyUI port)](https://github.com/PedroMarinhoDev/ComfyUI-Drama3) | 35.9B (MoE, 3B active) | Oct 2026 | — | ✓ | ✓ | **44.1k** | tags + desc | Research (non-commercial) |
| [Fish Speech 1.5](https://huggingface.co/fishaudio/fish-speech-1.5) | ~500M | Nov 2024 | — | ✓ | ✓ | **44.1k** | — | CC-BY-NC-SA 4.0 |
| [Fish Speech S2-Pro](https://huggingface.co/fishaudio/s2-pro) | 4B | Mar 2026 | — | ✓ | ✓ (80+) | **44.1k** | tags | Research (non-commercial) |
| [Higgs Audio v3 TTS](https://huggingface.co/bosonai/higgs-audio-v3-tts-4b) | 4B | Jun 2026 | — | ✓ | ✓ (100) | 24k | tags | Research (NC) |
| [Hojo-TTS-Light 80M](https://huggingface.co/HojoAI/Hojo-TTS-Light) | 167M (89.4M LM + 20.3M codec enc + 45.0M dec + 12.0M spk) | Aug 2026 | — | ✓ | ✓ (zh+en) | 24k | — | Apache 2.0 |
| [IndexTTS-2](https://huggingface.co/IndexTeam/IndexTTS-2) | 1.5B | Jun 2025 | — | ✓ | ✓ (zh+en) | 22.05k | emo-ref + desc + knob | bilibili Model License |
| [IndexTTS-2.5](https://huggingface.co/IndexTeam/IndexTTS-2.5) | 0.97B | Aug 2026 | — | ✓ | ✓ (5) | 22.05k | emo-ref + desc + knob | bilibili Model License |
| [LongCat-AudioDiT 1B](https://huggingface.co/meituan-longcat/LongCat-AudioDiT-1B) | 1.42B | Mar 2026 | — | ✓ | ✓ (zh+en) | 24k | — | MIT |
| [LongCat-AudioDiT 3.5B](https://huggingface.co/meituan-longcat/LongCat-AudioDiT-3.5B) | 3.83B | Mar 2026 | — | ✓ | ✓ (zh+en) | 24k | — | MIT |
| [Mars5-TTS](https://huggingface.co/Camb-ai/mars5-tts) | 1.2B | Jun 2024 | — | ✓ | — | 24k | — | AGPL-3.0 |
| [MetaVoice-1B](https://huggingface.co/metavoiceio/metavoice-1B-v0.1) | 1.2B | Feb 2024 | — | ✓ | — | **48k** | — | Apache 2.0 |
| [MioTTS 0.1B](https://huggingface.co/Aratako/MioTTS-0.1B) | 0.1B | Feb 2026 | — | ✓ | ✓ (en+ja) | **44.1k** | — | Falcon-LLM |
| [MioTTS 0.6B](https://huggingface.co/Aratako/MioTTS-0.6B) | 0.6B | Feb 2026 | — | ✓ | ✓ (en+ja) | **44.1k** | — | Apache 2.0 |
| [MiraTTS](https://huggingface.co/YatharthS/MiraTTS) | 0.5B | Dec 2025 | — | ✓ | — | **48k** | knob | MIT |
| [Miso TTS 8B](https://huggingface.co/MisoLabs/MisoTTS) | 8.2B | May 2026 | — | ✓ | — (en) | 24k | — | Modified MIT |
| [MOSS-TTS v1.0](https://huggingface.co/OpenMOSS-Team/MOSS-TTS) | 8B (Qwen3) | Feb 2026 | — | ✓ | ✓ (20) | 24k | — | Apache 2.0 |
| [MOSS-TTS v1.5](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-v1.5) | 8B (Qwen3) | May 2026 | — | ✓ | ✓ (31) | 24k | tags (pause) | Apache 2.0 |
| [MOSS-TTS-Nano](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Nano) | 100M | Apr 2026 | — | ✓ | ✓ (zh+en) | **48k** | — | Apache 2.0 |
| [NeuTTS Air](https://huggingface.co/neuphonic/neutts-air) | 748M | Sep 2025 | — | ✓ | — | 24k | — | Apache 2.0 |
| [NeuTTS Nano](https://huggingface.co/neuphonic/neutts-nano-q4-gguf) | 229M | Dec 2025 | — | ✓ | ✓ (4) | 24k | — | Apache 2.0 |
| [OmniVoice](https://huggingface.co/k2-fsa/OmniVoice) | ~1B | Mar 2026 | — | ✓ | ✓ (600+) | 24k | tags\* | Apache 2.0 code / CC-BY-NC weights |
| [OpenVoice v2](https://huggingface.co/myshell-ai/OpenVoiceV2) | ~100M | Apr 2024 | — | ✓ | ✓ | 22.05k | knob | MIT |
| [Pocket-TTS v4](https://github.com/kyutai-labs/pocket-tts) | 100M | Jan 2026 | — | ✓ | ✓ (7) | 24k | — | Apache 2.0 |
| [Qwen3-TTS 0.6B Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base) | 0.6B | Jan 2026 | — | ✓ | ✓ (10) | 24k | — | Apache 2.0 |
| [Qwen3-TTS 1.7B Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) | 1.7B | Jan 2026 | — | ✓ | ✓ (10) | 24k | — | Apache 2.0 |
| [Qwen3-TTS 1.7B (CUDA-graph)](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) | 1.7B | Jan 2026 | — | ✓ | ✓ (10) | 24k | — | Apache 2.0 weights / MIT wrapper |
| [Sesame CSM-1B](https://huggingface.co/sesame/csm-1b) | 1B | Mar 2025 | — | ✓ | — | 24k | — | Apache 2.0 |
| [Sopro V2 Turbo](https://huggingface.co/samuel-vitorino/sopro-v2-turbo) | 120M | Aug 2026 | — | ✓ | ✓ (4) | 24k | — | Apache 2.0 |
| [Sopro V2 Turbo (streaming)](https://huggingface.co/samuel-vitorino/sopro-v2-turbo) | 120M | Aug 2026 | — | ✓ | ✓ (4) | 24k | — | Apache 2.0 |
| [Step-Audio-EditX](https://huggingface.co/stepfun-ai/Step-Audio-EditX) | 3B | Oct 2025 | — | ✓ | — | 24k | tags + desc | Apache 2.0 |
| [StyleTTS 2](https://github.com/yl4579/StyleTTS2) | ~148M | Jun 2023 | — | ✓ | — | 24k | knob | MIT |
| [VibeVoice 1.5B](https://huggingface.co/microsoft/VibeVoice-1.5B) | 1.5B | Aug 2025 | — | ✓ | — | 24k | — | MIT |
| [VibeVoice 7B](https://huggingface.co/vibevoice/VibeVoice-7B) | 7B | Sep 2025 | — | ✓ | — | 24k | — | MIT |
| [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) | 2B | Apr 2026 | — | ✓ | ✓ (30) | **48k** | desc | Apache 2.0 |
| [VoxMel 0.3B](https://huggingface.co/VoxDance-Lab/VoxMel-0.3B) | 441M (428M model + 13.5M Vocos) | Nov 2026 | — | ✓ | ✓ (zh+en) | 24k | — | Apache 2.0 |
| [VoxMel 0.6B](https://huggingface.co/VoxDance-Lab/VoxMel-0.6B) | 704M (690M model + 13.5M Vocos) | Nov 2026 | — | ✓ | ✓ (zh+en) | 24k | — | Apache 2.0 |
| [VoXtream3](https://huggingface.co/herimor/voxtream3) | 573M (473M gen + 96M Mimi + 4.5M spk) | Dec 2026 | — | ✓ | ✓ (80) | 24k | knob | MIT + Apache 2.0 code / CC-BY-NC 4.0 weights |
| [WavTTS](https://github.com/cwx-worst-one/WavTTS) | 0.67B | May 2026 | — | ✓ | ✓ (zh+en) | **16k** | — | MIT code / CC-BY-NC 4.0 weights |
| [ZipVoice](https://huggingface.co/k2-fsa/ZipVoice) | 123M | Jun 2025 | — | ✓ | ✓ (zh+en) | 24k | — | Apache 2.0 |
| [Zonos v0.1](https://huggingface.co/Zyphra/Zonos-v0.1-transformer) | 1.6B | Feb 2025 | — | ✓ | ✓ | **44.1k** | emo-ref + knob | Apache 2.0 |
| [Zonos2](https://huggingface.co/Zyphra/Zonos2) | 8B (MoE, ~900M active) | Jun 2026 | — | ✓ | — | **44.1k** | knob | Apache 2.0 |
| [ZONOS3-Small (NVFP4, RAM offload)](https://huggingface.co/Zyphra/ZONOS3-Small) | 61B (MoE, 3.9B active; NVFP4 experts) | Dec 2026 | — | ✓ | ✓ (100+) | **44.1k** | tags + desc | Apache 2.0 |

> **Expressive column** — what explicit emotion/delivery control the model offers: `tags` = inline cues in the text itself (`(laughs)`, `[sigh]`, `<laugh>`); `desc` = natural-language style/emotion instructions; `knob` = numeric or preset parameter (exaggeration, style enum, pitch/speed); `emo-ref` = emotion conditioned on a separate reference clip or emotion vector; `—` = none (for cloning models, expression simply follows the reference clip). `*` = caveat applies. Exact syntax, sources, and caveats per model: **[docs/expressive-control.md](expressive-control.md)**. Note the bench feeds every model the same plain prompts for fairness, so these features are not exercised in any score.

Full per-model gotchas + license details: **[docs/known-issues.md](known-issues.md)**. Models considered but excluded: **[docs/considered.md](considered.md)**.

> **Predefined vs Cloning.** *Predefined* models have fixed/selectable speaker voices baked into the weights — they speak with no reference needed. *Cloning* (zero-shot) models have **no voice of their own**: they synthesize whatever voice you hand them as a reference clip at inference. Given no reference, a pure zero-shot model falls back to a bundled sample (this bench uses `chris_hemsworth_15s.wav`), so its "default voice" is just a clone of that clip. A few models do both (e.g. Voxtral has 20 presets *and* cloning).

> **Qwen3-TTS rows.** `qwentts_06b_custom` (0.6B CustomVoice) is the only Qwen row with real preset voices (9 timbres) and sits on the Default board; its `instruct` style control is not supported at 0.6B (the `qwen-tts` package ignores it for 0b6 despite the card), hence `—` in Expressive. The 0.6B **Base** checkpoint (`qwentts_06b`), like both 1.7B Base rows, is **reference-only** — Base has no model-native preset voice, so its no-reference run clones the house `chris_hemsworth_15s.wav` and it appears under Cloning, never Default. Its cloning *lens* is disabled by an intermittent decode runaway (identical input yielded 12.9 s of audio on one call and 655.3 s on the next) — see [docs/known-issues.md](known-issues.md).

> Rig availability: Voxtral is Mac (MLX, preset-voice only) + Linux (vLLM, cloning); Fish S2-Pro / MetaVoice / Step-Audio-EditX / Higgs Audio v3 / dots.tts / Zonos2 / Orpheus / CosyVoice 3 are Linux-only (CUDA) — Higgs v3 is the one **server-backed** model (it runs via a Docker `sgl-omni` HTTP server, not an in-process load), dots.tts and Zonos2 require Linux-only dependencies/compiled CUDA kernels, and Orpheus (vLLM) + CosyVoice 3 (cu121 / torch 2.3.1) have no Blackwell-compatible Windows path; TontaubeV1.1 (int4) is Linux-only (CPU + CUDA) because upstream does not support native Windows; Echo-TTS and DramaBox are Windows + Linux (CUDA-only, no CPU/MPS; DramaBox needs ~18 GB VRAM). Fish Audio Drama 3 is Windows + Linux through the third-party ComfyUI-Drama3 port (CUDA-only; experts offloaded to system RAM, so it needs ~48 GB RAM and ~24 GB VRAM) — its row measures that port, not Fish's own server. The rest run on Windows + Linux CUDA, most on CPU/MPS too. Per-rig speed + samples on the [Demos site](https://5uck1ess.github.io/tts-bench/).

## Voice cloning

**71 of the 111 tracked models can clone** a voice from a reference clip. Three reference formats supported (wav only / wav + transcript / HF-gated wav). Drop a reference into `reference/`, then `python bench.py --reference reference/myvoice.wav`.

Reference-format docs + the blind-vote cloning ranking (28 cloning models, human-preference A/B, frozen at 397 votes; the [live arena](https://5uck1ess-tts-arena.hf.space) holds the current vote totals and Elo): **[docs/cloning.md](cloning.md)**.
