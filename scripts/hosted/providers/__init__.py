from .batch_a import (CartesiaSonic36, FishDrama3, FishS3Pro, Gemini38FlashTTS, InworldTTS2,
                      SpeechifySimba35, Voxtral3TTS)
from .batch_b import (AssemblyTTS1, DeepgramFluxTTS, SmallestLightning31Pro, SonioxTTS2,
                      StepAudio3TTS, XaiTTS)
from .batch_c import (HeyGenVoice1, MaiVoice21, MiniMaxSpeech28HD, MurfFalcon21, OpenAIMiniTTS,
                      VuiLuna)
from .batch_d import AsyncFlash15, BlandSpeech3, GradiumTTS, SpeechmaticsTTS
from .boson import BosonHiggs31
from .elevenlabs import ElevenV4, ElevenV4Turbo
from .giggy import GiggyTTS
from .openai_realtime import OpenAIRealtime21
from .palabra import PalabraTTS
from .phonic import PhonicMerritt
from .resemble import ResembleUltra
from .rime import RimeCoda
from .spero import SperoV1
from .voicefinder import VoicefinderVoyager1
from .ws import AssemblyTTS1WS, CartesiaSonic36WS, NeuTTSMaxWS

# Cartesia, AssemblyAI and NeuTTS-Max run on their WebSocket transport (faster first speech, see ws.py).
ADAPTERS = {a.slug: a for a in (
    ElevenV4, ElevenV4Turbo, RimeCoda, GiggyTTS,
    CartesiaSonic36WS, Gemini38FlashTTS, InworldTTS2, SpeechifySimba35, FishDrama3, FishS3Pro, Voxtral3TTS,
    XaiTTS, AssemblyTTS1WS, SonioxTTS2, StepAudio3TTS, SmallestLightning31Pro, DeepgramFluxTTS,
    MaiVoice21, VuiLuna, OpenAIMiniTTS, MurfFalcon21, HeyGenVoice1, MiniMaxSpeech28HD,
    OpenAIRealtime21, BlandSpeech3, GradiumTTS, AsyncFlash15, SpeechmaticsTTS, PalabraTTS,
    ResembleUltra, VoicefinderVoyager1, PhonicMerritt, BosonHiggs31, SperoV1, NeuTTSMaxWS)}
from . import clone  # noqa: E402,F401  (registers cloning on the adapter classes)
