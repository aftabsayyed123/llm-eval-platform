"""Close the loop: answers users disliked become new test cases, so the next model change is tested on them."""
from sqlalchemy import select

from evalkit.datasets import append_items
from evalkit.store import Feedback, Trace


def harvest(session, out_path: str) -> int:
    rows = session.execute(select(Feedback, Trace).join(Trace, Feedback.trace_id == Trace.id)
                           .where(Feedback.rating < 0, Feedback.harvested == 0)).all()
    items, seen = [], set()
    for feedback, trace in rows:
        feedback.harvested = 1
        if trace.id in seen:
            continue
        seen.add(trace.id)
        items.append({"id": f"fb-{trace.id[:12]}", "input": trace.input, "reference": None, "context": trace.context,
                      "tags": ["from-feedback", "needs-reference", trace.app],
                      "expected_keywords": []})
    if items:
        append_items(out_path, items)
    session.commit()
    return len(items)
