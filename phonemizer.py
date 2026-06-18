import json
import re
from pathlib import Path
from typing import List

DICT_PATH = Path("/home/alfis/RePack/Crap/PiperFastAPI/dict.json")

class Phonemizer:
    def __init__(self, voice_manager):
        self.voice_manager = voice_manager
        self.dict = self._load_dict()

    def _load_dict(self) -> dict:
        if DICT_PATH.exists():
            with open(DICT_PATH, "r") as f:
                return json.load(f)
        return {}

    def save_dict(self):
        with open(DICT_PATH, "w") as f:
            json.dump(self.dict, f, indent=2)

    def add_word(self, word: str, phonemes: str):
        self.dict[word.strip()] = phonemes.strip()
        self.save_dict()

    def remove_word(self, word: str):
        if word in self.dict:
            del self.dict[word]
            self.save_dict()
    
    def reload_dict(self):
        self.dict = self._load_dict()

    def apply_dictionary(self, text: str) -> str:
        """Remplace les mots du dictionnaire par leur transcription phonémique inline [[...]]."""
        for word, phon in self.dict.items():
            # Pattern insensible à la casse, mot entier
            pattern = re.compile(r'\b' + re.escape(word) + r'\b', re.IGNORECASE)
            text = pattern.sub(f"[[{phon}]]", text)
        return text

    def phonemize(self, text: str, voice_id: str) -> List[List[str]]:
        """Retourne une liste de phonèmes par phrase pour la voix donnée."""
        voice = self.voice_manager.get_voice(voice_id)
        # Appliquer le dictionnaire
        text = self.apply_dictionary(text)
        # Piper phonemize retourne une liste de listes de phonèmes
        return voice.phonemize(text)