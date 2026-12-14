import re
from typing import Optional, Dict

# Matches times like 13:00, 9:30, 1pm, 10 am
_TIME_PATTERNS = [
    r"\b([01]?\d|2[0-3]):[0-5]\d\b",     # 13:00
    r"\b(1[0-2]|0?[1-9])\s?(am|pm)\b",   # 1pm, 10 am
]

def extract_time(text: str) -> Optional[str]:
    t = (text or "").lower()
    for pat in _TIME_PATTERNS:
        m = re.search(pat, t)
        if m:
            return m.group(0)
    return None

def extract_guest_count(text: str) -> Optional[int]:
    t = (text or "").lower()
    m = re.search(r"\b(\d+)\s?(guests?|people|persons?)\b", t)
    if m:
        try:
            return int(m.group(1))
        except ValueError:
            return None
    return None

def extract_slots(text: str) -> Dict[str, str]:
    """
    Extract simple slots from a user message.
    Returns dict like: {"time": "1pm", "guests": "2"}
    """
    slots: Dict[str, str] = {}

    time_val = extract_time(text)
    if time_val:
        slots["time"] = time_val

    guests = extract_guest_count(text)
    if guests is not None:
        slots["guests"] = str(guests)

    return slots