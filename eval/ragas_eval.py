"""Ragas context recall and precision, dense vs hybrid. No LLM or API key needed.

The "reference context" of a question is every indexed chunk on its golden page
that contains its evidence phrase. Ragas compares retrieved chunks to those by
string similarity.

Run:  python eval/ragas_eval.py
"""
import asyncio
import json
import sys
from pathlib import Path

import nest_asyncio

# Ragas switches on nest_asyncio when imported, which breaks asyncio on Python
# 3.14. A plain script does not need it, so make that call do nothing.
nest_asyncio.apply = lambda *args, **kwargs: None

from ragas import SingleTurnSample
from ragas.metrics import NonLLMContextPrecisionWithReference, NonLLMContextRecall

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src" / "rag"))
import config
from retrieve import get_client, search


def norm(text: str) -> str:
    return " ".join(text.replace("\u00ad", "").split()).lower()


async def main():
    golden = json.loads((HERE / "golden.json").read_text(encoding="utf-8"))
    points, _ = get_client().scroll(config.COLLECTION, limit=100_000, with_payload=True)
    chunks = [p.payload for p in points]
    cases = []
    for item in golden:
        reference = [c["text"] for c in chunks
                     if c["file"] == item["file"] and c["page"] in item["pages"]
                     and norm(item["evidence"]) in norm(c["text"])]
        if reference:
            cases.append((item["question"], reference))

    metrics = {"context_recall": NonLLMContextRecall(),
               "context_precision": NonLLMContextPrecisionWithReference()}
    report = {"questions_scored": len(cases), "questions_skipped": len(golden) - len(cases)}
    for mode in ("dense", "hybrid"):
        totals = dict.fromkeys(metrics, 0.0)
        for question, reference in cases:
            found = [c["text"] for c in search(question, "admin", mode=mode)]
            sample = SingleTurnSample(retrieved_contexts=found, reference_contexts=reference)
            for name, metric in metrics.items():
                totals[name] += await metric.single_turn_ascore(sample)
        report[mode] = {name: round(total / len(cases), 3) for name, total in totals.items()}

    print(json.dumps(report, indent=2))
    (HERE / "ragas_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
