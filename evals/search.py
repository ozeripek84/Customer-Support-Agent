"""Recall of the policy search, without any language model. uv run python evals/search.py"""

import json
import random
from pathlib import Path

from scoring import scenarios

from support_agent import policies


def main() -> None:
    cases = [c for name in ("dev", "exam1", "exam2") for c in scenarios(name) if c.get("evidence")]
    ids = [d.metadata["id"] for d in policies.load()]
    missing = {e for c in cases for e in c["evidence"]} - set(ids)
    assert not missing, missing
    hits = {1: 0, 3: 0, 5: 0}
    rows = []
    for c in cases:
        found = [d.metadata["id"] for d in policies.search(c["says"], k=5)]
        rank = next((i for i, f in enumerate(found, start=1) if f in c["evidence"]), None)
        rows.append({"id": c["id"], "says": c["says"], "want": c["evidence"], "rank": rank, "found": found})
        for k in hits:
            hits[k] += bool(rank and rank <= k)
    # control: the same number of sections, drawn at random
    dice = random.Random(0)
    lucky = (
        sum(any(e in dice.sample(ids, 5) for e in c["evidence"]) for c in cases for _ in range(1000)) / 1000
    )
    out = {
        "questions": len(cases),
        "sections": len(ids),
        "recall": hits,
        "random_at_5": round(lucky, 1),
        "rows": rows,
    }
    path = Path(__file__).parent / "results" / "search.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print({k: v for k, v in out.items() if k != "rows"})
    for r in rows:
        if r["rank"] is None or r["rank"] > 3:
            print(r["id"], r["rank"], r["says"], r["want"], r["found"])


if __name__ == "__main__":
    main()
