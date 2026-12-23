"""Does the assistant say "I don't know" when it should, and only then?

Asks every question in unanswerable.json (should be refused) and a sample of
golden questions (should be answered). Needs GROQ_API_KEY or ANTHROPIC_API_KEY.

Run:  python eval/refusal_eval.py
"""
import json
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src" / "rag"))
import config
from answer import answer, is_refusal

SAMPLE_EVERY = 4      # every 4th golden question
PAUSE_SECONDS = 15    # stays inside a free plan's per-minute limits
FAILURES = ("The free answer limit", "The answer service is not available")


def score(cases, ask, pause=0.0):
    """cases: dicts with question, role and should_refuse."""
    results = []
    for case in cases:
        text = ask(case["question"], case["role"])["answer"]
        if text.startswith(FAILURES):  # an outage is not a refusal or an answer
            raise RuntimeError(text)
        results.append({**case, "answer": text, "refused": is_refusal(text)})
        time.sleep(pause)

    def share(should_refuse):
        group = [r for r in results if r["should_refuse"] == should_refuse]
        correct = sum(r["refused"] == should_refuse for r in group)
        return {"correct": correct, "total": len(group)}

    return {"refused_when_it_should": share(True),
            "answered_when_it_should": share(False),
            "results": results}


def load_cases():
    unanswerable = json.loads((HERE / "unanswerable.json").read_text(encoding="utf-8"))
    golden = json.loads((HERE / "golden.json").read_text(encoding="utf-8"))
    cases = [{"question": u["question"], "role": u.get("role", "admin"),
              "should_refuse": True} for u in unanswerable]
    cases += [{"question": g["question"], "role": "admin", "should_refuse": False}
              for g in golden[::SAMPLE_EVERY]]
    return cases


def main():
    load_dotenv(config.ROOT / ".env")
    if not (os.getenv("GROQ_API_KEY") or os.getenv("ANTHROPIC_API_KEY")):
        sys.exit("Set GROQ_API_KEY or ANTHROPIC_API_KEY in .env first.")
    report = score(load_cases(), answer, PAUSE_SECONDS)
    for name in ("refused_when_it_should", "answered_when_it_should"):
        print(f"{name}: {report[name]['correct']} of {report[name]['total']}")
    (HERE / "refusal_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Details saved to eval/refusal_results.json")


if __name__ == "__main__":
    main()
