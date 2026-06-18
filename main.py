import os
import io
import wave
import inspect
import asyncio
import logging
import functools
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, UploadFile, File, Query
from fastapi.responses import Response, FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, field_validator
from dataclasses import dataclass

from voice_manager import VoiceManager
from phonemizer import Phonemizer
from queue_manager import QueueManager
from ffmpeg_utils import convert_audio, SUPPORTED_FORMATS

# ── Configuration globale ────────────────────────────────────────────────
VOICES_DIR = Path(os.getenv("VOICES_DIR", "voices"))
ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "*").split(",")
MAX_TEXT_LENGTH = 5000
MAX_SYNTH_WORKERS = int(os.getenv("MAX_SYNTH_WORKERS", "2"))
DEFAULT_RESPONSE_FORMAT = "wav"
DEFAULT_VOICE = ""  # vide = première voix installée

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("piper-tts")

# ── Instances globales ───────────────────────────────────────────────────
voice_mgr = VoiceManager()
phonemizer_inst = Phonemizer(voice_mgr)
queue_mgr = QueueManager(max_concurrent=MAX_SYNTH_WORKERS)

@asynccontextmanager
async def lifespan(app: FastAPI):
    import shutil
    if not shutil.which("ffmpeg"):
        logger.warning("ffmpeg non trouvé, conversion audio désactivée.")
    yield

app = FastAPI(title="Piper TTS Portal", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")

# ── Modèles Pydantic ─────────────────────────────────────────────────────
class SynthRequest(BaseModel):
    text: str
    voice: str = ""
    speaker_id: int | None = None
    volume: float = 1.0
    length_scale: float = 0.9
    noise_scale: float = 0.65
    noise_w_scale: float = 0.8
    response_format: str = DEFAULT_RESPONSE_FORMAT

    @field_validator("text")
    @classmethod
    def text_not_empty(cls, v):
        v = v.strip()
        if not v:
            raise ValueError("empty text")
        if len(v) > MAX_TEXT_LENGTH:
            raise ValueError(f"text too long (max {MAX_TEXT_LENGTH})")
        return v

    @field_validator("response_format")
    @classmethod
    def format_supported(cls, v):
        if v not in SUPPORTED_FORMATS:
            raise ValueError(f"Unsupported format: {v}")
        return v


class OpenAICompatibleSpeechRequest(BaseModel):
    model: str = "piper"
    input: str
    voice: str = ""
    response_format: str = "mp3"
    speed: float = 1.0
    speaker_id: int | None = None
    volume: float = 1.0
    noise_scale: float = 0.65
    noise_w_scale: float = 0.8

    @field_validator("input")
    @classmethod
    def validate_input(cls, v):
        if not v.strip():
            raise ValueError("input is empty")
        if len(v) > MAX_TEXT_LENGTH:
            raise ValueError("input too long")
        return v


class PhonemizeRequest(BaseModel):
    text: str
    voice: str = ""


class PhonemesSynthesisRequest(BaseModel):
    phonemes: list[list[str]]
    voice: str = ""
    speaker_id: int | None = None
    response_format: str = "wav"
    volume: float = 1.0
    length_scale: float = 0.9
    noise_scale: float = 0.65
    noise_w_scale: float = 0.8


class DownloadVoiceRequest(BaseModel):
    voice_id: str


# ── Dataclass config synthèse ─────────────────────────────────────────────
@dataclass
class SynthConfig:
    volume: float = 1.0
    length_scale: float = 0.9
    noise_scale: float = 0.65
    noise_w_scale: float = 0.8
    speaker_id: int | None = None


# ── Helpers ──────────────────────────────────────────────────────────────
def _resolve_voice(voice_id: str) -> str:
    """Retourne voice_id si fourni, sinon la première voix installée."""
    if voice_id:
        return voice_id
    installed = voice_mgr.list_installed()
    if not installed:
        raise HTTPException(404, "Aucune voix installée.")
    return installed[0]["id"]


def _wav_bytes_from_pcm(pcm: bytes, sample_rate=22050, channels=1, sampwidth=2) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(sampwidth)
        w.setframerate(sample_rate)
        w.writeframes(pcm)
    return buf.getvalue()


def _call_synthesize_wav(voice, text: str, wav_file, cfg: SynthConfig):
    """
    Adapte l'appel à synthesize_wav selon la signature de la version Piper installée.

    Signatures connues :
      synthesize_wav(text, wav_file, syn_config=SynthesisConfig(...))   ← piper-tts ≥ 1.2
      synthesize_wav(text, wav_file, length_scale, noise_scale, ...)    ← anciennes versions
      synthesize_wav(text, wav_file)                                    ← version minimale
    """
    sig = inspect.signature(voice.synthesize_wav)
    params = set(sig.parameters.keys())

    # Construit le SynthesisConfig natif si disponible,
    # en y incluant speaker_id quand le constructeur l'accepte.
    def _make_native_config():
        try:
            from piper import SynthesisConfig
            syn_sig_params = inspect.signature(SynthesisConfig).parameters
            kw = dict(
                volume=cfg.volume,
                length_scale=cfg.length_scale,
                noise_scale=cfg.noise_scale,
                noise_w_scale=cfg.noise_w_scale,
            )
            # Certaines versions de piper intègrent speaker_id dans SynthesisConfig
            if cfg.speaker_id is not None and "speaker_id" in syn_sig_params:
                kw["speaker_id"] = cfg.speaker_id
            return SynthesisConfig(**{k: v for k, v in kw.items() if k in syn_sig_params})
        except Exception:
            return None

    # Kwargs multi-speaker pour les signatures qui l'acceptent directement
    speaker_kwargs = {}
    if cfg.speaker_id is not None and "speaker_id" in params:
        speaker_kwargs["speaker_id"] = cfg.speaker_id

    if "syn_config" in params:
        native = _make_native_config()
        if native is not None:
            voice.synthesize_wav(text, wav_file, syn_config=native, **speaker_kwargs)
        else:
            # Fallback paramètres à plat
            kw = {k: getattr(cfg, k) for k in ("length_scale", "noise_scale", "noise_w_scale", "volume") if k in params}
            voice.synthesize_wav(text, wav_file, **kw, **speaker_kwargs)
    elif "length_scale" in params:
        kw = {k: getattr(cfg, k) for k in ("length_scale", "noise_scale", "noise_w_scale", "volume") if k in params}
        voice.synthesize_wav(text, wav_file, **kw, **speaker_kwargs)
    else:
        voice.synthesize_wav(text, wav_file, **speaker_kwargs)


async def synthesize_and_convert(text: str, voice_id: str, cfg: SynthConfig, out_format: str) -> bytes:
    voice = voice_mgr.get_voice(voice_id)
    logger.info(f"Synthèse → voix='{voice_id}' speaker_id={cfg.speaker_id} length_scale={cfg.length_scale}")

    def _run():
        buf = io.BytesIO()
        wav_file = wave.open(buf, "wb")
        try:
            _call_synthesize_wav(voice, text, wav_file, cfg)
        finally:
            wav_file.close()
        return buf.getvalue()

    loop = asyncio.get_running_loop()
    wav = await loop.run_in_executor(None, _run)
    if out_format == "wav":
        return wav
    return await loop.run_in_executor(None, convert_audio, wav, out_format)


# ── Routes ───────────────────────────────────────────────────────────────

@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    return Response(status_code=204)

@app.get("/")
async def index():
    return FileResponse("static/index.html")

@app.get("/health")
async def health():
    installed = voice_mgr.list_installed()
    return {
        "status": "ok",
        "piper_available": True,
        "loaded_voices": len(voice_mgr.cache),
        "loaded_voice_ids": list(voice_mgr.cache.keys()),
        "installed_voices": len(installed),
        "queue": await queue_mgr.status(),
    }

@app.get("/defaults")
async def defaults():
    return {
        "max_text_length": MAX_TEXT_LENGTH,
        "volume": 1.0,
        "length_scale": 0.9,
        "noise_scale": 0.65,
        "noise_w_scale": 0.8,
    }

@app.post("/synthesize")
async def synthesize(req: SynthRequest):
    voice_id = _resolve_voice(req.voice)
    if not voice_mgr.metadata.get(voice_id):
        raise HTTPException(404, f"Voix '{voice_id}' introuvable.")

    cfg = SynthConfig(
        volume=req.volume,
        length_scale=req.length_scale,
        noise_scale=req.noise_scale,
        noise_w_scale=req.noise_w_scale,
        speaker_id=req.speaker_id,
    )

    await queue_mgr.acquire()
    try:
        audio = await synthesize_and_convert(req.text, voice_id, cfg, req.response_format)
    except Exception:
        logger.exception("Erreur de synthèse")
        raise HTTPException(500, "Erreur interne")
    finally:
        queue_mgr.release()

    return Response(
        content=audio,
        media_type=f"audio/{req.response_format}",
        headers={"Content-Disposition": f'inline; filename="synthesis.{req.response_format}"'},
    )

@app.post("/synthesize/stream")
async def synthesize_stream(req: SynthRequest):
    """
    Variante streaming : envoie les chunks WAV au fur et à mesure de la synthèse.
    Toujours en WAV (format brut streamable sans ré-encodage). Utile pour les
    longs textes ou clients supportant le streaming audio.
    """
    voice_id = _resolve_voice(req.voice)
    if not voice_mgr.metadata.get(voice_id):
        raise HTTPException(404, f"Voix '{voice_id}' introuvable.")

    voice = voice_mgr.get_voice(voice_id)
    cfg = SynthConfig(
        volume=req.volume,
        length_scale=req.length_scale,
        noise_scale=req.noise_scale,
        noise_w_scale=req.noise_w_scale,
        speaker_id=req.speaker_id,
    )

    from piper import SynthesisConfig as PiperSynthesisConfig

    syn_cfg = PiperSynthesisConfig(
        speaker_id=cfg.speaker_id,
        length_scale=cfg.length_scale,
        noise_scale=cfg.noise_scale,
        noise_w_scale=cfg.noise_w_scale,
        volume=cfg.volume,
    )

    text = phonemizer_inst.apply_dictionary(req.text)

    async def _generate():
        import numpy as _np
        loop = asyncio.get_running_loop()

        # En-tête WAV minimal (taille inconnue → 0xFFFFFFFF = streaming WAV)
        # Certains lecteurs (VLC, ffmpeg) acceptent ce format.
        sample_rate = voice.config.sample_rate
        # RIFF header avec taille inconnue
        yield b"RIFF" + (0xFFFFFFFF).to_bytes(4, "little") + b"WAVE"
        yield b"fmt " + (16).to_bytes(4, "little")  # sous-chunk taille
        yield (1).to_bytes(2, "little")              # PCM
        yield (1).to_bytes(2, "little")              # mono
        yield sample_rate.to_bytes(4, "little")
        yield (sample_rate * 2).to_bytes(4, "little")  # byte rate
        yield (2).to_bytes(2, "little")              # block align
        yield (16).to_bytes(2, "little")             # bits/sample
        yield b"data" + (0xFFFFFFFF).to_bytes(4, "little")

        await queue_mgr.acquire()
        try:
            def _iter_chunks():
                for chunk in voice.synthesize(text, syn_config=syn_cfg):
                    yield chunk.audio_int16_bytes

            # synthesize() est synchrone : on l'itère dans un thread
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                gen = _iter_chunks()
                while True:
                    try:
                        pcm = await loop.run_in_executor(pool, next, gen)
                        yield pcm
                    except StopIteration:
                        break
        finally:
            queue_mgr.release()

    return StreamingResponse(
        _generate(),
        media_type="audio/wav",
        headers={"Content-Disposition": 'inline; filename="synthesis_stream.wav"'},
    )

# --- OpenAI compatibles ---
@app.get("/v1/models")
async def list_models():
    voices = voice_mgr.list_installed()
    return {"data": [{"id": v["id"], "object": "model"} for v in voices], "object": "list"}

@app.post("/v1/audio/speech")
async def openai_speech(req: OpenAICompatibleSpeechRequest):
    voice_id = _resolve_voice(req.voice)
    if voice_id not in voice_mgr.metadata:
        raise HTTPException(404, f"Voice '{voice_id}' not found.")

    text = phonemizer_inst.apply_dictionary(req.input)  # ← ici

    cfg = SynthConfig(
        volume=req.volume,
        length_scale=max(0.1, 1.0 / req.speed) if req.speed > 0 else 0.9,
        noise_scale=req.noise_scale,
        noise_w_scale=req.noise_w_scale,
        speaker_id=req.speaker_id,
    )

    await queue_mgr.acquire()
    try:
        audio = await synthesize_and_convert(text, voice_id, cfg, req.response_format)  # ← text au lieu de req.input
    except Exception:
        logger.exception("OpenAI speech error")
        raise HTTPException(500, "Internal server error")
    finally:
        queue_mgr.release()
    return Response(content=audio, media_type=f"audio/{req.response_format}")

# --- Phonémisation ---
@app.post("/v1/phonemize")
async def phonemize_text(req: PhonemizeRequest):
    voice_id = _resolve_voice(req.voice)
    try:
        phonemes = phonemizer_inst.phonemize(req.text, voice_id)
        return {"phonemes": phonemes}
    except Exception as e:
        logger.exception("Phonemization failed")
        raise HTTPException(500, str(e))

@app.post("/v1/audio/from-phonemes")
async def synthesize_from_phonemes(req: PhonemesSynthesisRequest):
    voice_id = _resolve_voice(req.voice)
    voice = voice_mgr.get_voice(voice_id)
    loop = asyncio.get_running_loop()
    cfg = SynthConfig(
        volume=req.volume,
        length_scale=req.length_scale,
        noise_scale=req.noise_scale,
        noise_w_scale=req.noise_w_scale,
        speaker_id=req.speaker_id,
    )

    def _run_phonemes():
        """
        Synthèse depuis une liste de phrases de phonèmes (list[list[str]]).

        piper-tts >= 1.2 n'expose PAS synthesize_phonemes.
        On utilise directement la chaîne :
          phonemes_to_ids() -> phoneme_ids_to_audio() -> assemblage WAV
        """
        import numpy as _np
        from piper import SynthesisConfig

        syn_cfg = SynthesisConfig(
            speaker_id=cfg.speaker_id,
            length_scale=cfg.length_scale,
            noise_scale=cfg.noise_scale,
            noise_w_scale=cfg.noise_w_scale,
            volume=cfg.volume,
        )
        logger.info(
            f"Synthèse phonèmes -> speaker_id={cfg.speaker_id} "
            f"length_scale={cfg.length_scale} phrases={len(req.phonemes)}"
        )

        all_pcm: list[bytes] = []
        sample_rate = voice.config.sample_rate

        for sentence_phonemes in req.phonemes:
            if not sentence_phonemes:
                continue
            phoneme_ids = voice.phonemes_to_ids(sentence_phonemes)
            audio_result = voice.phoneme_ids_to_audio(phoneme_ids, syn_cfg)
            # phoneme_ids_to_audio peut renvoyer (audio, alignments) si include_alignments=True
            if isinstance(audio_result, tuple):
                audio_float = audio_result[0]
            else:
                audio_float = audio_result

            # Normalisation + volume (réplique du comportement interne de synthesize())
            max_val = _np.max(_np.abs(audio_float))
            if max_val > 1e-8 and syn_cfg.normalize_audio:
                audio_float = audio_float / max_val
            if syn_cfg.volume != 1.0:
                audio_float = audio_float * syn_cfg.volume
            audio_float = _np.clip(audio_float, -1.0, 1.0).astype(_np.float32)

            pcm = (_np.clip(audio_float * 32767.0, -32767.0, 32767.0)
                   .astype(_np.int16).tobytes())
            all_pcm.append(pcm)

        if not all_pcm:
            raise ValueError("Aucun phonème valide à synthétiser.")

        return _wav_bytes_from_pcm(b"".join(all_pcm), sample_rate=sample_rate)

    await queue_mgr.acquire()
    try:
        wav = await loop.run_in_executor(None, _run_phonemes)
        audio = wav if req.response_format == "wav" else await loop.run_in_executor(None, convert_audio, wav, req.response_format)
    except Exception:
        logger.exception("Phoneme synthesis error")
        raise HTTPException(500, "Erreur interne")
    finally:
        queue_mgr.release()
    return Response(content=audio, media_type=f"audio/{req.response_format}")

# --- Gestion des voix ---
@app.get("/v1/voices")
async def list_voices_detailed():
    return voice_mgr.list_installed()

@app.get("/v1/voices/available")
async def available_voices():
    return await voice_mgr.get_catalog()

@app.post("/v1/voices/download")
async def download_voice(req: DownloadVoiceRequest):
    try:
        await voice_mgr.download_voice(req.voice_id)
        return {"status": "ok", "message": f"Voix {req.voice_id} téléchargée"}
    except Exception as e:
        raise HTTPException(400, str(e))

MAX_UPLOAD_SIZE = int(os.getenv("MAX_UPLOAD_SIZE_MB", "500")) * 1024 * 1024

@app.post("/v1/voices/upload")
async def upload_voice(onnx: UploadFile = File(...), json_file: UploadFile = File(None)):
    if not onnx.filename.endswith(".onnx"):
        raise HTTPException(400, "Le fichier doit avoir l'extension .onnx")
    if json_file is None:
        raise HTTPException(400, "Le fichier .onnx.json de configuration est obligatoire.")
    if not json_file.filename.endswith(".json"):
        raise HTTPException(400, "Le second fichier doit être un .json (config de la voix).")

    voice_id = Path(onnx.filename).stem

    onnx_data = await onnx.read()
    if len(onnx_data) > MAX_UPLOAD_SIZE:
        raise HTTPException(413, f"Fichier .onnx trop volumineux (max {MAX_UPLOAD_SIZE // 1024 // 1024} Mo).")
    # Vérification basique du magic bytes ONNX (protobuf)
    if not onnx_data[:4] in (b"\x08\x09", b"\x08\x08", b"\x08\x07", b"\x08\x06") and not onnx_data[:2] == b"\x08":
        logger.warning(f"Upload '{voice_id}' : magic bytes ONNX suspects (premiers octets: {onnx_data[:4].hex()})")

    json_data = await json_file.read()
    try:
        import json as _json
        cfg_check = _json.loads(json_data)
        required_keys = {"num_symbols", "phoneme_id_map", "audio", "espeak"}
        missing = required_keys - cfg_check.keys()
        if missing:
            raise HTTPException(400, f"Fichier JSON invalide, clés manquantes : {missing}")
    except (ValueError, UnicodeDecodeError) as e:
        raise HTTPException(400, f"Fichier JSON illisible : {e}")

    with open(VOICES_DIR / f"{voice_id}.onnx", "wb") as f:
        f.write(onnx_data)
    with open(VOICES_DIR / f"{voice_id}.onnx.json", "wb") as f:
        f.write(json_data)

    num_speakers = cfg_check.get("num_speakers", 1)
    speaker_id_map = cfg_check.get("speaker_id_map", {})
    lang = cfg_check.get("espeak", {}).get("voice", "")
    voice_mgr.add_installed_voice(voice_id, {
        "name": voice_id,
        "custom": True,
        "language": lang,
        "num_speakers": num_speakers,
        "speaker_id_map": speaker_id_map,
    })
    return {"status": "ok", "voice_id": voice_id, "num_speakers": num_speakers}

@app.delete("/v1/voices/{voice_id}")
async def delete_voice(voice_id: str):
    if voice_mgr.delete_voice(voice_id):
        return {"status": "ok"}
    raise HTTPException(404, "Voix introuvable")

# --- Queue ---
@app.get("/queue")
async def queue_status():
    return await queue_mgr.status()

# --- Dictionnaire de prononciation ---
@app.get("/dict")
async def get_dict():
    return phonemizer_inst.dict

@app.post("/dict")
async def add_dict_entry(word: str = Query(...), phonemes: str = Query(...)):
    phonemizer_inst.add_word(word, phonemes)
    phonemizer_inst.reload_dict()
    return {"status": "ok"}

@app.delete("/dict/{word}")
async def delete_dict_entry(word: str):
    phonemizer_inst.remove_word(word)
    return {"status": "ok"}