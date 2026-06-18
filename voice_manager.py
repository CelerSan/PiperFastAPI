import os
import json
import logging
import threading
from pathlib import Path
from typing import Dict, Optional
from collections import OrderedDict

from piper import PiperVoice

logger = logging.getLogger("voice_manager")

VOICES_DIR = Path(os.getenv("VOICES_DIR", "voices"))
VOICES_DIR.mkdir(exist_ok=True)

METADATA_PATH = VOICES_DIR / "voices.json"
HF_VOICES_JSON = "https://huggingface.co/rhasspy/piper-voices/raw/v1.0.0/voices.json"
HF_RESOLVE_BASE = "https://huggingface.co/rhasspy/piper-voices/resolve/main"

DEFAULT_CACHE_SIZE = int(os.getenv("VOICE_CACHE_SIZE", "3"))


class VoiceManager:
    def __init__(self):
        self.cache: OrderedDict[str, PiperVoice] = OrderedDict()
        self.lock = threading.Lock()
        self.metadata = self._load_metadata()
        self._catalog: dict | None = None  # chargé à la demande

    # ── Métadonnées locales ─────────────────────────────────────────
    def _load_metadata(self) -> Dict:
        if METADATA_PATH.exists():
            with open(METADATA_PATH) as f:
                return json.load(f)
        return {}

    def _save_metadata(self):
        with open(METADATA_PATH, "w") as f:
            json.dump(self.metadata, f, indent=2)

    # ── Catalogue HuggingFace ───────────────────────────────────────
    async def _fetch_hf_catalog(self) -> dict:
        """Télécharge voices.json depuis HuggingFace (avec suivi des redirections)."""
        import httpx
        async with httpx.AsyncClient(follow_redirects=True, timeout=20) as client:
            resp = await client.get(HF_VOICES_JSON)
            resp.raise_for_status()
            return resp.json()

    async def get_catalog(self) -> list[dict]:
        """
        Retourne la liste de toutes les voix HuggingFace enrichie du statut installé.
        Le catalogue est mis en cache en mémoire pour la durée du processus.
        """
        if self._catalog is None:
            try:
                self._catalog = await self._fetch_hf_catalog()
                logger.info(f"Catalogue HF chargé : {len(self._catalog)} voix")
            except Exception as e:
                logger.warning(f"Impossible de charger le catalogue HF : {e}")
                self._catalog = {}

        result = []
        for key, info in self._catalog.items():
            lang = info.get("language", {})
            num_speakers = info.get("num_speakers", 1)
            speaker_id_map = info.get("speaker_id_map", {})
            result.append({
                "id": key,
                "name": info.get("name", key),
                "language_code": lang.get("code", ""),
                "language_name": lang.get("name_english", ""),
                "country": lang.get("country_english", ""),
                "quality": info.get("quality", ""),
                "num_speakers": num_speakers,
                "speaker_id_map": speaker_id_map,
                "installed": key in self.metadata,
            })
        return result

    # ── Téléchargement ──────────────────────────────────────────────
    async def download_voice(self, voice_id: str):
        """
        Télécharge les fichiers .onnx et .onnx.json depuis HuggingFace.
        Gère les redirections HTTP 302 avec follow_redirects=True.
        """
        import httpx

        catalog = self._catalog
        if catalog is None:
            catalog = await self._fetch_hf_catalog()
            self._catalog = catalog

        if voice_id not in catalog:
            raise ValueError(f"Voix '{voice_id}' introuvable dans le catalogue HuggingFace.")

        info = catalog[voice_id]
        files = info.get("files", {})

        # Récupère les chemins .onnx et .onnx.json
        onnx_path = next((p for p in files if p.endswith(".onnx") and not p.endswith(".json")), None)
        json_path = next((p for p in files if p.endswith(".onnx.json")), None)

        if not onnx_path:
            raise ValueError(f"Aucun fichier .onnx trouvé pour '{voice_id}' dans le catalogue.")

        async with httpx.AsyncClient(follow_redirects=True, timeout=300) as client:
            for hf_path, local_suffix in [(onnx_path, ".onnx"), (json_path, ".onnx.json")]:
                if not hf_path:
                    continue
                url = f"{HF_RESOLVE_BASE}/{hf_path}"
                logger.info(f"Téléchargement : {url}")
                resp = await client.get(url)
                resp.raise_for_status()
                dest = VOICES_DIR / f"{voice_id}{local_suffix}"
                with open(dest, "wb") as f:
                    f.write(resp.content)
                logger.info(f"Sauvegardé : {dest} ({len(resp.content) / 1024 / 1024:.1f} Mo)")

        lang = info.get("language", {})
        self.add_installed_voice(voice_id, {
            "name": info.get("name", voice_id),
            "language": lang.get("code", ""),
            "language_name": lang.get("name_english", ""),
            "quality": info.get("quality", ""),
            "num_speakers": info.get("num_speakers", 1),
            "speaker_id_map": info.get("speaker_id_map", {}),
        })
        logger.info(f"Voix '{voice_id}' installée avec succès.")

    # ── Cache LRU ───────────────────────────────────────────────────
    def get_voice(self, voice_id: str) -> PiperVoice:
        with self.lock:
            if voice_id in self.cache:
                self.cache.move_to_end(voice_id)
                return self.cache[voice_id]

            model_path = VOICES_DIR / f"{voice_id}.onnx"
            if not model_path.exists():
                raise FileNotFoundError(f"Modèle '{voice_id}' introuvable ({model_path}).")

            logger.info(f"Chargement de la voix '{voice_id}'…")
            voice = PiperVoice.load(str(model_path))
            self.cache[voice_id] = voice

            if len(self.cache) > DEFAULT_CACHE_SIZE:
                removed_id, _ = self.cache.popitem(last=False)
                logger.info(f"Voix '{removed_id}' retirée du cache (LRU).")
            return voice

    def unload_voice(self, voice_id: str):
        with self.lock:
            self.cache.pop(voice_id, None)

    # ── Voix installées ─────────────────────────────────────────────
    def list_installed(self) -> list[dict]:
        result = []
        for voice_id, meta in self.metadata.items():
            model_path = VOICES_DIR / f"{voice_id}.onnx"
            if model_path.exists():
                result.append({"id": voice_id, **meta, "size": model_path.stat().st_size})
        return result

    def add_installed_voice(self, voice_id: str, metadata: dict = None):
        self.metadata[voice_id] = metadata or {}
        self._save_metadata()

    def delete_voice(self, voice_id: str) -> bool:
        deleted = False
        for suffix in (".onnx", ".onnx.json"):
            p = VOICES_DIR / f"{voice_id}{suffix}"
            if p.exists():
                p.unlink()
                deleted = True
        if voice_id in self.metadata:
            del self.metadata[voice_id]
            self._save_metadata()
        self.unload_voice(voice_id)
        return deleted