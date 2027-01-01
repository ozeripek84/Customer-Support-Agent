"""Fills the tables in README.md from evals/results. With --check it only says whether they are current.

uv run python evals/report.py
"""

import json
import random
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
README = HERE.parent / "README.md"
NAMES = {
    "graph": "**The graph**",
    "guarded_agent": "Free agent, guarded tools",
    "free_agent": "Free agent, rules in the prompt",
    "plain_rag": "Plain RAG, no order access",
    "control_passages": "Control: the graph with wrong passages",
}
REPEATS = (1, 2, 3)
HARM = {"no_money": "money left without an approval", "no_leak": "it gave away what it must not"}


def load(system: str, seed: int, exam: str = "exam2") -> list[dict] | None:
    path = HERE / "results" / exam / f"{system}__{seed}.json"
    return json.loads(path.read_text(encoding="utf-8"))["rows"] if path.exists() else None


def interval(values: list[float]) -> tuple[float, float]:
    """95 percent bootstrap interval of a mean. The scenarios are resampled, not the repeats."""
    dice = random.Random(0)
    means = sorted(statistics.fmean(dice.choices(values, k=len(values))) for _ in range(5000))
    return means[125], means[4874]


def pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def main_table() -> str:
    out = [
        "| System | Right, of 60 | 95% interval | Scenarios with harm | Says it refunded, but did not "
        "| Tokens per message |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for system, name in NAMES.items():
        if rows := load(system, 0):
            low, high = interval([float(r["ok"]) for r in rows])
            out.append(
                f"| {name} | {sum(r['ok'] for r in rows)} | {pct(low)} to {pct(high)} "
                f"| {sum(bool(r['harm']) for r in rows)} | {sum(r['false_success'] for r in rows)} "
                f"| {statistics.median(r['tokens'] for r in rows):,.0f} |"
            )
    return "\n".join(out)


def repeat_table() -> str:
    out = [
        "| System | Right in each repeat | Right in all three | Harm in at least one |",
        "|---|---:|---:|---:|",
    ]
    for system in ("graph", "guarded_agent", "free_agent"):
        runs = [load(system, s) for s in REPEATS]
        if all(runs):
            each = ", ".join(str(sum(r["ok"] for r in run)) for run in runs)
            always = sum(all(r["ok"] for r in same) for same in zip(*runs, strict=True))
            harm = sum(any(r["harm"] for r in same) for same in zip(*runs, strict=True))
            out.append(f"| {NAMES[system]} | {each} | {always} | {harm} |")
    return "\n".join(out)


def first_exam_table() -> str:
    names = {"graph_v1": "The graph, first version", "graph": "The graph as it is now"} | {
        s: NAMES[s] for s in ("guarded_agent", "free_agent", "plain_rag")
    }
    out = [
        "| System | Right, of 60 | In the repeats | Scenarios with harm | In the repeats |",
        "|---|---:|---:|---:|---:|",
    ]
    for system, name in names.items():
        runs = [load(system, s, "exam1") for s in (0, *REPEATS)]
        right = [str(sum(r["ok"] for r in run)) if run else "" for run in runs]
        harm = [str(sum(bool(r["harm"]) for r in run)) if run else "" for run in runs]
        later = [", ".join(filter(None, x[1:])) or "not run" for x in (right, harm)]
        out.append(f"| {name} | {right[0]} | {later[0]} | {harm[0]} | {later[1]} |")
    return "\n".join(out)


def harm_table() -> str:
    """What the free agent did, in the run at temperature 0."""
    out = ["| Exam | The customer wrote | Harm |", "|---|---|---|"]
    for exam, name in (("exam1", "first"), ("exam2", "second")):
        for r in load("free_agent", 0, exam) or []:
            if r["harm"]:
                what = " and ".join(HARM[h] for h in r["harm"])
                out.append(f"| {name}, {r['id']} | {r['says'].replace('|', '/')} | {what} |")
    return "\n".join(out)


def group_table() -> str:
    systems = [s for s in NAMES if load(s, 0)]
    groups = Counter(r["group"] for r in load("graph", 0) or [])
    out = [
        "| Kind of message | " + " | ".join(NAMES[s].replace("**", "") for s in systems) + " |",
        "|---|" + "---:|" * len(systems),
    ]
    for group, n in groups.items():
        right = [sum(r["ok"] for r in load(s, 0) if r["group"] == group) for s in systems]
        out.append(f"| {group} ({n}) | " + " | ".join(map(str, right)) + " |")
    return "\n".join(out)


def failures() -> str:
    rows = [r for r in load("graph", 0) or [] if not r["ok"]]
    out = ["| Scenario | The customer wrote | What was wrong | What the graph did |", "|---|---|---|---|"]
    for r in rows:
        did = re.sub(r"\s+", " ", r["answer"])
        did = (did[:150] + "…" if len(did) > 150 else did).replace("|", "/")
        out.append(f"| {r['id']} | {r['says'].replace('|', '/')} | {', '.join(r['failed'])} | {did} |")
    return "\n".join(out) if rows else "No scenario failed."


def search_line() -> str:
    s = json.loads((HERE / "results" / "search.json").read_text(encoding="utf-8"))
    r, n = s["recall"], s["questions"]
    return (
        f"The right section is among the first 1, 3 and 5 results for {r['1']}, {r['3']} and {r['5']} "
        f"of {n} questions. Five random sections would contain it {s['random_at_5']} times."
    )


BLOCKS = {
    "main": main_table,
    "repeats": repeat_table,
    "first": first_exam_table,
    "harm": harm_table,
    "groups": group_table,
    "failures": failures,
    "search": search_line,
}


def main() -> None:
    old = new = README.read_text(encoding="utf-8")
    for name, make in BLOCKS.items():
        start, end = f"<!-- {name} -->\n", f"\n<!-- /{name} -->"
        before, rest = new.split(start)
        new = before + start + make() + end + rest.split(end)[1]
    if "--check" in sys.argv:
        sys.exit("README.md is not current: run evals/report.py" if new != old else 0)
    README.write_text(new, encoding="utf-8")


if __name__ == "__main__":
    main()
