import os
import io
import wave
import asyncio
import logging
import threading
from contextlib import contextmanager, asynccontextmanager
from concurrent.futures import ThreadPoolExecutor
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, field_validator

# ── Piper import (graceful fallback) ───────────────────────────────────────
try:
    from piper import PiperVoice, SynthesisConfig
    PIPER_AVAILABLE = True
except ImportError:
    PIPER_AVAILABLE = False

# ── Configuration ──────────────────────────────────────────────────────────
# Chemin du modèle via variable d'environnement (fallback local)
VOICE_PATH = os.getenv("PIPER_VOICE_PATH", "voices/Revi.onnx")

# Limitation de concurrence pour la synthèse CPU‑intensive
MAX_SYNTH_WORKERS = int(os.getenv("MAX_SYNTH_WORKERS", "2"))

SUPPRESS_AUDIO_LOGS = os.getenv("SUPPRESS_AUDIO_LOGS", "true").lower() == "true"
MAX_TEXT_LENGTH = 5000

# CORS – en production, restreindre l'origine via variable d'environnement
ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "*").split(",")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("piper-tts")

# ── Verrou pour la redirection thread‑safe de stderr ──────────────────────
_stderr_lock = threading.Lock()

@contextmanager
def suppress_stderr():
    """Redirige stderr de manière thread‑safe pour masquer les logs Piper."""
    if not SUPPRESS_AUDIO_LOGS:
        yield
        return
    with _stderr_lock:
        devnull = os.open(os.devnull, os.O_WRONLY)
        old_stderr = os.dup(2)
        os.dup2(devnull, 2)
        os.close(devnull)
        try:
            yield
        finally:
            os.dup2(old_stderr, 2)
            os.close(old_stderr)

# ── Application FastAPI ────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Charge le modèle au démarrage et nettoie à l'arrêt."""
    global _voice, synth_executor
    # Vérification du fichier vocal
    if PIPER_AVAILABLE:
        if not os.path.isfile(VOICE_PATH):
            logger.warning(f"Fichier vocal introuvable : {VOICE_PATH}. Piper sera indisponible.")
        else:
            try:
                _voice = PiperVoice.load(VOICE_PATH)
                logger.info(f"Modèle vocal chargé : {VOICE_PATH}")
            except Exception as e:
                logger.error(f"Échec du chargement du modèle : {e}")
                _voice = None
    # Pool dédié pour les synthèses
    synth_executor = ThreadPoolExecutor(max_workers=MAX_SYNTH_WORKERS)
    yield
    # Nettoyage
    synth_executor.shutdown(wait=True)

app = FastAPI(title="Piper TTS Portal", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["POST", "GET"],
    allow_headers=["Content-Type"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")

# ── Singleton du modèle vocal et pool ─────────────────────────────────────
_voice: "PiperVoice | None" = None
synth_executor: ThreadPoolExecutor = None  # sera initialisé dans lifespan

# ── Models ────────────────────────────────────────────────────────────────
class SynthRequest(BaseModel):
    text: str
    volume: float = 1.0
    length_scale: float = 0.9
    noise_scale: float = 0.65
    noise_w_scale: float = 0.8

    @field_validator("text")
    @classmethod
    def text_not_empty_and_not_too_long(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("Le texte ne peut pas être vide.")
        if len(v) > MAX_TEXT_LENGTH:
            raise ValueError(f"Le texte dépasse {MAX_TEXT_LENGTH} caractères.")
        return v

    @field_validator("volume")
    @classmethod
    def volume_range(cls, v: float) -> float:
        if v < 0:
            raise ValueError("Le volume doit être positif.")
        if v > 5.0:
            raise ValueError("Le volume ne peut excéder 5.0.")
        return v

    @field_validator("length_scale", "noise_scale", "noise_w_scale")
    @classmethod
    def positive_and_bounded(cls, v: float) -> float:
        if v < 0:
            raise ValueError("Les paramètres audio doivent être positifs.")
        if v > 3.0:
            raise ValueError("Les paramètres audio ne peuvent excéder 3.0.")
        return v

# ── Helpers ──────────────────────────────────────────────────────────────
def _synthesize_blocking(text: str, config: "SynthesisConfig") -> bytes:
    """Synthèse bloquante (exécutée dans le pool dédié)."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(22050)
        with suppress_stderr():
            _voice.synthesize_wav(text, wav, syn_config=config)
    buf.seek(0)
    return buf.read()

# ── Routes ────────────────────────────────────────────────────────────────
@app.get("/")
async def index():
    return FileResponse("static/index.html")

@app.post("/synthesize")
async def synthesize(req: SynthRequest):
    if not PIPER_AVAILABLE or _voice is None:
        raise HTTPException(status_code=503, detail="Service de synthèse indisponible.")

    config = SynthesisConfig(
        volume=req.volume,
        length_scale=req.length_scale,
        noise_scale=req.noise_scale,
        noise_w_scale=req.noise_w_scale,
        normalize_audio=True,
    )

    try:
        loop = asyncio.get_running_loop()
        wav_bytes = await loop.run_in_executor(
            synth_executor, _synthesize_blocking, req.text, config
        )
    except Exception:
        logger.exception("Erreur lors de la synthèse vocale")
        raise HTTPException(status_code=500, detail="Erreur interne du serveur.")

    # Retour direct du contenu, le streaming est inutile ici
    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={"Content-Disposition": 'inline; filename="synthesis.wav"'},
    )

@app.get("/defaults")
async def defaults():
    """Expose les valeurs par défaut pour le frontend."""
    fields = SynthRequest.model_fields
    return {
        "max_text_length": MAX_TEXT_LENGTH,
        "volume": fields["volume"].default,
        "length_scale": fields["length_scale"].default,
        "noise_scale": fields["noise_scale"].default,
        "noise_w_scale": fields["noise_w_scale"].default,
    }

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "piper_available": PIPER_AVAILABLE and _voice is not None,
        "voice": VOICE_PATH,
    }