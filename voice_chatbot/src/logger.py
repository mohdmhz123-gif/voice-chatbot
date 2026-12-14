from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


LOG_PATH = Path("logs/conversation_log.csv")


def init_log_file(path: Path = LOG_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    if not path.exists():
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "timestamp_utc",
                "mode",
                "user_input",
                "recognised_text",
                "intent",
                "confidence",
                "method",
                "pending_before",
                "pending_after",
                "reply"
            ])


def log_turn(
    mode: str,
    user_input: str,
    recognised_text: str,
    intent: str,
    confidence: float,
    pending_before: Optional[str],
    pending_after: Optional[str],
    reply: str,
    method: str = "semantic",
    path: Path = LOG_PATH,
) -> None:
    init_log_file(path)

    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")

    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            ts,
            mode,
            user_input,
            recognised_text,
            intent,
            f"{confidence:.4f}",
            method,
            pending_before or "",
            pending_after or "",
            reply
        ])