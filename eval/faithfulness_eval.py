"""Ragas faithfulness: are the claims in each answer supported by its sources?

A second model call judges each answer (1.0 = every claim is supported). The
judge is the same Groq model that writes the answers, so treat the score as a
check, not as independent proof. Needs GROQ_API_KEY.

Run:  python eval/faithfulness_eval.py
"""
import asyncio
import json
import os
import sys
import time
from pathlib import Path

import nest_asyncio

nest_asyncio.apply = lambda *args, **kwargs: None  # see ragas_eval.py

from dotenv import load_dotenv
from ragas import SingleTurnSample
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import Faithfulness

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src" / "rag"))
import config
from answer import answer

SAMPLE_EVERY = 4     # every 4th golden question
PAUSE_SECONDS = 30   # stays inside a free plan's tokens-per-minute limit
FAILURES = ("The free answer limit", "The answer service is not available")


async def evaluate(questions, ask, judge, pause=0.0):
    metric = Faithfulness(llm=LangchainLLMWrapper(judge))
    scored, refused = [], []
    for question in questions:
        reply = ask(question, "admin")
        if reply["answer"].startswith(FAILURES):
            raise RuntimeError(reply["answer"])
        if not reply["citations"]:  # "I don't know" makes no claims to check
            refused.append(question)
            continue
        sample = SingleTurnSample(
            user_input=question, response=reply["answer"],
            retrieved_contexts=[c["snippet"] for c in reply["citations"]])
        score = await metric.single_turn_ascore(sample)
        scored.append({"question": question, "answer": reply["answer"],
                       "faithfulness": round(float(score), 3)})
        time.sleep(pause)
    values = [s["faithfulness"] for s in scored if s["faithfulness"] == s["faithfulness"]]
    mean = round(sum(values) / len(values), 3) if values else None
    return {"faithfulness": mean, "answers_scored": len(values),
            "refused": refused, "results": scored}


def main():
    load_dotenv(config.ROOT / ".env")
    if not os.getenv("GROQ_API_KEY"):
        sys.exit("Set GROQ_API_KEY in .env first.")
    from langchain_openai import ChatOpenAI
    judge = ChatOpenAI(model=config.GROQ_MODEL, api_key=os.environ["GROQ_API_KEY"],
                       base_url="https://api.groq.com/openai/v1", max_retries=3)
    golden = json.loads((HERE / "golden.json").read_text(encoding="utf-8"))
    questions = [g["question"] for g in golden[::SAMPLE_EVERY]]
    report = asyncio.run(evaluate(questions, answer, judge, PAUSE_SECONDS))
    print(f"faithfulness: {report['faithfulness']} over {report['answers_scored']} answers "
          f"({len(report['refused'])} refused)")
    (HERE / "faithfulness_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Details saved to eval/faithfulness_results.json")


if __name__ == "__main__":
    main()
