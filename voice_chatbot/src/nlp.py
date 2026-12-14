from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
from sentence_transformers import SentenceTransformer


class IntentClassifier:
    def __init__(self, intents_path: str = "data/intents.json", model_name: str = "all-MiniLM-L6-v2"):
        self.intents_path = intents_path
        self.model = SentenceTransformer(model_name)

        data = json.loads(Path(intents_path).read_text(encoding="utf-8"))
        self.intents = data["intents"]

        self.example_texts: List[str] = []
        self.example_intents: List[str] = []

        for intent in self.intents:
            name = intent["name"]
            for ex in intent.get("examples", []):
                self.example_texts.append(ex)
                self.example_intents.append(name)

        if self.example_texts:
            self.example_emb = self.model.encode(self.example_texts, normalize_embeddings=True)
        else:
            self.example_emb = np.array([])

    def get_intent_responses(self) -> Dict[str, List[str]]:
        return {i["name"]: i.get("responses", []) for i in self.intents}

    def _keyword_fallback(self, text: str) -> Optional[str]:
        t = (text or "").lower().strip()

        if any(k in t for k in ["emergency", "fire", "gas", "ambulance", "police", "help urgently"]):
            return "EMERGENCY"

        if any(k in t for k in ["wifi", "wi-fi", "internet", "network", "password"]):
            return "WIFI"

        if any(k in t for k in ["keybox", "access code", "entry code", "door code", "check in instructions", "how do i enter", "how do i get in", "how to enter"]):
            return "CHECK_IN_INSTRUCTIONS"

        if "check in" in t or "check-in" in t or "arrival" in t:
            return "CHECK_IN"

        if "check out" in t or "check-out" in t or "checkout" in t or "leave" in t:
            return "CHECK_OUT"

        if any(k in t for k in ["rule", "rules", "smoke", "smoking", "party", "pets", "quiet"]):
            return "HOUSE_RULES"

        if any(k in t for k in ["parking", "park", "car park"]):
            return "PARKING"

        if any(k in t for k in ["amenities", "amenity", "included", "facilities", "towels", "heating", "kitchen", "washing machine"]):
            return "AMENITIES"

        if any(k in t for k in ["address", "location", "directions", "how do i get", "where is the place", "where is it"]):
            return "ADDRESS_DIRECTIONS"

        if any(k in t for k in ["how many guests", "guest count", "number of guests", "how many people"]):
            return "GUEST_COUNT"

        if t in {"ok", "okay", "yes", "no", "thanks", "thank you", "no thanks", "all good"}:
            return "CONFIRMATION"

        return None

    def predict(self, text: str, threshold: float = 0.40) -> Tuple[str, float, str]:
        """
        Returns (intent_name, confidence, method)
        method = semantic | keyword_fallback | unknown
        """
        text = (text or "").strip()
        if not text or len(self.example_texts) == 0:
            return "UNKNOWN", 0.0, "unknown"

        q = self.model.encode([text], normalize_embeddings=True)[0]
        sims = np.dot(self.example_emb, q)

        best_idx = int(np.argmax(sims))
        best_score = float(sims[best_idx])
        best_intent = self.example_intents[best_idx]

        if best_score >= threshold:
            return best_intent, best_score, "semantic"

        kw_intent = self._keyword_fallback(text)
        if kw_intent:
            return kw_intent, max(best_score, 0.60), "keyword_fallback"

        return "UNKNOWN", best_score, "unknown"