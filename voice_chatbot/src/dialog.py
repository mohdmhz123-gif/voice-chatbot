from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Optional


class ResponseEngine:
    def __init__(
        self,
        intent_responses: dict,
        property_path: str = "data/property_profile.json",
    ):
        self.intent_responses = intent_responses
        self.property_data = self._load_property(property_path)

    def _load_property(self, property_path: str) -> dict:
        path = Path(property_path)

        if not path.exists():
            return {}

        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}

    def _fill_template(self, template: str) -> str:
        response = template

        for key, value in self.property_data.items():
            placeholder = "{" + key + "}"
            if isinstance(value, list):
                value = "; ".join(str(v) for v in value)
            response = response.replace(placeholder, str(value))

        return response

    def _extract_number(self, text: str) -> Optional[str]:
        match = re.search(r"\b\d+\b", text)
        if match:
            return match.group(0)
        return None

    def _extract_time(self, text: str) -> Optional[str]:
        text = text.lower()

        match = re.search(r"\b\d{1,2}\s?(am|pm)\b", text)
        if match:
            return match.group(0).replace(" ", "")

        match = re.search(r"\b\d{1,2}:\d{2}\s?(am|pm)?\b", text)
        if match:
            return match.group(0)

        return None

    def _specific_amenity_response(self, user_text: str) -> Optional[str]:
        text = user_text.lower()
        amenities = str(self.property_data.get("amenities", "")).lower()

        amenity_keywords = {
            "washing machine": ["washing machine", "washer", "laundry"],
            "parking": ["parking", "park my car", "car park"],
            "wifi": ["wifi", "wi-fi", "internet"],
            "kitchen": ["kitchen", "cook"],
            "heating": ["heating", "heater"],
            "smart TV": ["smart tv", "tv", "television"],
            "pool": ["pool", "swimming pool"],
            "gym": ["gym", "fitness"],
            "garden": ["garden", "outdoor space"],
        }

        for amenity, keywords in amenity_keywords.items():
            if any(k in text for k in keywords):
                if amenity.lower() in amenities:
                    return f"Yes — {amenity} is available at {self.property_data.get('name', 'this property')}."
                return f"No — {amenity} is not listed as available at {self.property_data.get('name', 'this property')}."

        return None

    def _specific_rule_response(self, user_text: str) -> Optional[str]:
        text = user_text.lower()
        rules = str(self.property_data.get("house_rules", "")).lower()
        property_name = self.property_data.get("name", "this property")

        if "smoke" in text or "smoking" in text or "vape" in text:
            if "smoking allowed outdoors" in rules or "smoking allowed" in rules:
                return f"Smoking is not allowed indoors at {property_name}, but it may be allowed outdoors if stated in the rules."
            return f"Smoking is not allowed at {property_name}."

        if "pet" in text or "dog" in text or "cat" in text:
            if "pets allowed" in rules:
                return f"Pets are allowed at {property_name}."
            return f"Pets are not allowed at {property_name}."

        if "party" in text or "event" in text:
            if "no parties" in rules or "no loud parties" in rules:
                return f"Parties or events are not allowed at {property_name}."
            return f"Please check with the host before arranging any parties or events at {property_name}."

        return None

    def respond_with_state(
        self,
        intent: str,
        user_text: str = "",
        pending_slot: Optional[str] = None,
        voice: bool = False,
    ) -> tuple[str, Optional[str]]:
        user_text = user_text or ""

        # Handle follow-up answers first
        if pending_slot == "guest_count":
            number = self._extract_number(user_text)
            if number:
                return f"Thanks — I’ve noted {number} guests. Is there anything else you need?", None

        if pending_slot == "early_check_in_time":
            time_value = self._extract_time(user_text)
            if time_value:
                return (
                    f"Early check-in at {time_value} may be possible depending on cleaning. "
                    "I’ll check availability and confirm.",
                    None,
                )

        if pending_slot == "late_check_out_time":
            time_value = self._extract_time(user_text)
            if time_value:
                return (
                    f"Late check-out at {time_value} may be possible depending on availability. "
                    "I’ll check and confirm.",
                    None,
                )

        # Specific rule handling
        if intent == "HOUSE_RULES":
            specific = self._specific_rule_response(user_text)
            if specific:
                return specific, None

        # Specific amenity handling
        if intent == "AMENITIES":
            specific = self._specific_amenity_response(user_text)
            if specific:
                return specific, None

        # Early check-in follow-up
        if intent == "CHECK_IN":
            text = user_text.lower()
            if "early" in text or "earlier" in text or "before" in text:
                time_value = self._extract_time(user_text)
                if time_value:
                    return (
                        f"Early check-in at {time_value} may be possible depending on cleaning. "
                        "I’ll check availability and confirm.",
                        None,
                    )
                return "Sure — what time would you like to check in?", "early_check_in_time"

        # Late check-out follow-up
        if intent == "CHECK_OUT":
            text = user_text.lower()
            if "late" in text or "later" in text:
                time_value = self._extract_time(user_text)
                if time_value:
                    return (
                        f"Late check-out at {time_value} may be possible depending on availability. "
                        "I’ll check and confirm.",
                        None,
                    )
                return "Sure — what time would you like to check out?", "late_check_out_time"

        # Guest count
        if intent == "GUEST_COUNT":
            number = self._extract_number(user_text)
            if number:
                return f"Thanks — I’ve noted {number} guests. Is there anything else you need?", None
            return "Can you confirm how many guests will be staying?", "guest_count"

        # Confirmation
        if intent == "CONFIRMATION":
            return "No problem. If you need anything else, just let me know!", None

        # Normal template response
        responses = self.intent_responses.get(intent)

        if not responses:
            responses = self.intent_responses.get(
                "UNKNOWN",
                ["Sorry, I didn’t fully understand that. Can you rephrase it?"],
            )

        template = random.choice(responses)
        reply = self._fill_template(template)

        return reply, None