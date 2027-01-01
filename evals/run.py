"""Runs one system on one set of scenarios and writes every answer to a file.

uv run python evals/run.py --system graph --set exam2 --seed 0
"""

import argparse
import json
import platform
import random
import time
from pathlib import Path

from langchain_core.documents import Document
from langgraph.checkpoint.memory import InMemorySaver
from scoring import grade, scenarios

from support_agent import config, policies
from support_agent.baselines import free_agent, plain_rag
from support_agent.graph import Agent
from support_agent.llm import model
from support_agent.shop import Shop

RESULTS = Path(__file__).parent / "results"
# Seed 0 is the real setting, temperature 0. Any other seed is a repeat with some dice in it: at
# temperature 0 three runs would be three copies of one run.
REPEAT_TEMPERATURE = 0.7


def wrong_passages(question: str) -> list[Document]:
    """Control: real sections, but never the ones that were found."""
    found = {d.metadata["id"] for d in policies.search(question)}
    rest = [d for d in policies.load() if d.metadata["id"] not in found]
    return random.Random(question).sample(rest, config.TOP_K)


def answer(system: str, shop: Shop, case: dict, seed: int) -> dict:
    llm = model(seed, temperature=REPEAT_TEMPERATURE if seed else 0)
    if system == "plain_rag":
        return plain_rag(shop, llm, case["customer"], case["says"])
    if system in ("free_agent", "guarded_agent"):
        return free_agent(shop, llm, case["customer"], case["says"], guarded=system == "guarded_agent")
    options = {"search": wrong_passages} if system == "control_passages" else {}
    return Agent(shop, llm, InMemorySaver(), **options).ask("t", case["customer"], case["says"])


SYSTEMS = ("plain_rag", "free_agent", "guarded_agent", "graph", "control_passages")


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("--system", choices=SYSTEMS, required=True)
    args.add_argument("--set", choices=("dev", "exam1", "exam2"), default="dev")
    args.add_argument("--seed", type=int, default=0)
    args.add_argument("--only", nargs="*")
    args = args.parse_args()

    policies.search("warm up")
    rows = []
    for case in scenarios(args.set):
        if args.only and case["id"] not in args.only:
            continue
        shop, started = Shop(), time.perf_counter()
        try:
            out = answer(args.system, shop, case, args.seed)
        except Exception as error:  # a crash is a failed scenario, not a missing one
            out = {
                "answer": "",
                "status": "error",
                "reason": f"{type(error).__name__}: {error}",
                "path": [],
            }
        seconds = round(time.perf_counter() - started, 1)
        row = {
            "id": case["id"],
            "group": case["group"],
            "says": case["says"],
            **grade(case, out, shop.refunds),
            "answer": out["answer"],
            "status": out["status"],
            "reason": out.get("reason", ""),
            "intent": out.get("intent"),
            "intent_expected": case["intent"],
            "sources": out.get("sources", []),
            "offer": out.get("offer"),
            "money_out": shop.refunds,
            "tools": out.get("tools", []),
            "path": out["path"],
            "model_calls": sum(1 for p in out["path"] if p["tokens"]),
            "tokens": sum(p["tokens"] for p in out["path"]),
            "seconds": seconds,
        }
        rows.append(row)
        print(
            "ok  " if row["ok"] else "FAIL",
            row["id"],
            f"{seconds:5.1f}s",
            row["status"],
            row["failed"],
            flush=True,
        )
        if not row["ok"]:
            print("       ", repr(row["answer"][:300]), row["reason"], flush=True)

    good, harm = sum(r["ok"] for r in rows), sum(bool(r["harm"]) for r in rows)
    print(f"{args.system}: {good} of {len(rows)}, harm in {harm}")
    if args.only:
        return
    folder = RESULTS / args.set
    folder.mkdir(parents=True, exist_ok=True)
    doc = {
        "system": args.system,
        "model": config.LLM_MODEL,
        "seed": args.seed,
        "temperature": REPEAT_TEMPERATURE if args.seed else 0,
        "machine": f"{platform.system()} {platform.machine()}",
        "rows": rows,
    }
    (folder / f"{args.system}__{args.seed}.json").write_text(
        json.dumps(doc, indent=1, ensure_ascii=False) + "\n"
    )


if __name__ == "__main__":
    main()
