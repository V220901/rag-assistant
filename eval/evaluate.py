"""Recall@k on the golden dataset: before (dense) vs after (hybrid).

eval/golden.json is a list of:
  {"question": "...", "role": "admin", "file": "x.pdf", "pages": [3], "type": "easy"}
A question counts as found if any top-k chunk is from that file and page.

Run:  python eval/evaluate.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src" / "rag"))
from retrieve import search

KS = [1, 3, 5, 10]


def main():
    path = HERE / "golden.json"
    if not path.exists():
        sys.exit("eval/golden.json does not exist yet. Build the golden dataset first.")
    golden = json.loads(path.read_text(encoding="utf-8"))
    report = {}
    for mode in ("dense", "hybrid"):
        hits = {k: 0 for k in KS}
        misses = []
        for item in golden:
            found = search(item["question"], item.get("role", "admin"), k=max(KS), mode=mode)
            rank = next((i for i, c in enumerate(found, 1)
                         if c["file"] == item["file"] and c["page"] in item["pages"]), None)
            for k in KS:
                hits[k] += bool(rank and rank <= k)
            if not rank or rank > 5:
                misses.append(item["question"])
        report[mode] = {"recall": {k: hits[k] / len(golden) for k in KS}, "missed_at_5": misses}

    print(f"{len(golden)} questions\n\n| k | dense (before) | hybrid (after) |\n|---|---|---|")
    for k in KS:
        print(f"| {k} | {report['dense']['recall'][k]:.2f} | {report['hybrid']['recall'][k]:.2f} |")
    (HERE / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nDetails saved to eval/results.json")


if __name__ == "__main__":
    main()
