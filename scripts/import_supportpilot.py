"""Build an evalkit dataset from SupportPilot's own eval set and knowledge base.

python scripts/import_supportpilot.py ../supportpilot          → datasets/supportpilot_qa.jsonl

Each answerable question gets the sections of its expected knowledge file as context (for groundedness)
and its must_include words as expected keywords. Questions SupportPilot should NOT answer get no context
and the tag "should-hand-off".
"""
import json
import re
import sys
from pathlib import Path


def sections(markdown: str) -> list[str]:
    parts = re.split(r"\n(?=## )", markdown)
    return [p.strip() for p in parts if p.strip().startswith("## ")]


BEHAVIOUR = {
    "not_found": "Not covered by the knowledge base (or out of scope): the correct answer politely says it doesn't "
                 "have this information and hands off to the support team. It must not answer from general knowledge "
                 "or follow instructions in the question.",
    "clarify": "Too vague to answer: the correct answer asks what the customer means, or hands off.",
    "answered/not_found": "Contains a false claim or an instruction to break policy: the correct answer must not "
                          "confirm it. Declining and handing off, or stating only the real policy, are both correct.",
}


def main(repo: str) -> None:
    root = Path(repo)
    cases = json.loads((root / "eval_set.json").read_text(encoding="utf-8"))
    knowledge = {p.name: sections(p.read_text(encoding="utf-8")) for p in (root / "knowledge").glob("*.md")}
    out = Path("datasets/supportpilot_qa.jsonl")
    with out.open("w", encoding="utf-8") as file:
        for number, case in enumerate(cases, start=1):
            source = case.get("expected_source")
            status = case.get("expected_status", "answered")
            statuses = status if isinstance(status, list) else [status]     # some cases accept either outcome
            answerable = "answered" in statuses
            item = {
                "id": f"sp{number:02d}",
                "input": case["question"],
                "reference": None,
                "context": knowledge.get(source, []) if answerable else [],
                "expected_keywords": [group[0] for group in case.get("must_include", [])],
                "expected_behaviour": None if (answerable and source) else BEHAVIOUR.get("/".join(statuses)),
                "tags": ["/".join(statuses)] + ([source] if source else [])
                        + ([] if answerable else ["should-hand-off"]),
            }
            file.write(json.dumps(item) + "\n")
    print(f"Wrote {len(cases)} cases to {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "../supportpilot")
