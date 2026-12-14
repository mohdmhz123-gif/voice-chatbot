from __future__ import annotations

import json
import csv
from pathlib import Path
from typing import Dict, Any, List, Tuple

from src.nlp import IntentClassifier


def load_scenarios(path: str) -> List[Dict[str, Any]]:
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8"))


def evaluate_single_turn(
    scenarios_path: str = "data/test_scenarios.json",
    out_csv: str = "logs/eval_results.csv",
    threshold: float = 0.40,
) -> None:
    clf = IntentClassifier("data/intents.json")

    scenarios = load_scenarios(scenarios_path)
    Path("logs").mkdir(parents=True, exist_ok=True)

    total = len(scenarios)
    correct = 0
    avg_conf_sum = 0.0

    expected_unknown = 0
    correct_unknown = 0
    unexpected_unknown = 0

    confusion: Dict[Tuple[str, str], int] = {}
    rows = []

    for s in scenarios:
        sid = s.get("id", "")
        text = s["input"]
        expected = s["expected_intent"]

        predicted, conf, method = clf.predict(text, threshold=threshold)

        is_correct = (predicted == expected)
        if is_correct:
            correct += 1

        avg_conf_sum += conf

        if expected == "UNKNOWN":
            expected_unknown += 1
            if predicted == "UNKNOWN":
                correct_unknown += 1
        else:
            if predicted == "UNKNOWN":
                unexpected_unknown += 1

        confusion[(expected, predicted)] = confusion.get((expected, predicted), 0) + 1

        rows.append({
            "id": sid,
            "input": text,
            "expected_intent": expected,
            "predicted_intent": predicted,
            "confidence": round(conf, 4),
            "method": method,
            "correct": is_correct
        })

    accuracy = (correct / total) * 100 if total else 0.0
    avg_conf = (avg_conf_sum / total) if total else 0.0
    unexpected_fallback_rate = (unexpected_unknown / total) * 100 if total else 0.0
    unknown_handling = (correct_unknown / expected_unknown) * 100 if expected_unknown else 0.0

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["id", "input", "expected_intent", "predicted_intent", "confidence", "method", "correct"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print("\n=== Evaluation Summary (Single-turn) ===")
    print(f"Scenarios: {total}")
    print(f"Accuracy: {accuracy:.2f}% ({correct}/{total})")
    print(f"Average confidence: {avg_conf:.3f}")
    print(f"Unexpected fallback rate (predicted UNKNOWN but expected not UNKNOWN): "
          f"{unexpected_fallback_rate:.2f}% ({unexpected_unknown}/{total})")
    print(f"UNKNOWN handling (predicted UNKNOWN when expected UNKNOWN): "
          f"{unknown_handling:.2f}% ({correct_unknown}/{expected_unknown})")
    print(f"CSV saved to: {out_csv}")

    mistakes = [((e, p), c) for (e, p), c in confusion.items() if e != p]
    mistakes.sort(key=lambda x: x[1], reverse=True)

    if mistakes:
        print("\nTop confusions:")
        for (e, p), c in mistakes[:10]:
            print(f"- expected={e} predicted={p}: {c}")
    else:
        print("\nNo confusions found — all predictions matched expected intents.")


if __name__ == "__main__":
    evaluate_single_turn()