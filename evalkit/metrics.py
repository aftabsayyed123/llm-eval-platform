"""Deterministic metrics: free, instant and reproducible. Use them wherever they can answer the question;
use an LLM judge only for what they can't (tone, helpfulness, correctness of free text)."""
import json
import re
from collections import Counter

STOP = set("the a an and or to of in on for is are was were be been it its this that with as at by from your you we "
           "our us i me my can will may please if not no do does did has have had just yes yet since so also still "
           "simply sure make any all then there here now which who what how they them their".split())


def stem(word: str) -> str:
    """Tiny suffix stripper, so 'reported'/'report', 'delays'/'delay' and 'shipped'/'ships' count as the same word."""
    for suffix in ("ing", "ed", "es", "s"):
        if len(word) > len(suffix) + 2 and word.endswith(suffix):
            word = word[: -len(suffix)]
            break
    if len(word) > 3 and word[-1] == word[-2] and word[-1] not in "aeiou":   # shipp → ship, cancell → cancel
        word = word[:-1]
    return word[:-1] if len(word) > 3 and word.endswith("e") else word        # change / changed → chang


def words(text: str) -> list[str]:
    text = re.sub(r"n't\b", " not", (text or "").lower().replace("’", "'"))     # hasn't → has not
    return [stem(w) for w in re.findall(r"[a-z0-9]+", text) if w not in STOP and len(w) > 1]


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", (text or "").strip()) if len(s.strip()) > 3]


def token_f1(prediction: str, reference: str) -> float:
    pred, ref = Counter(words(prediction)), Counter(words(reference))
    overlap = sum((pred & ref).values())
    if not pred or not ref or overlap == 0:
        return 0.0
    precision, recall = overlap / sum(pred.values()), overlap / sum(ref.values())
    return round(2 * precision * recall / (precision + recall), 4)


def keyword_recall(prediction: str, keywords: list[str]) -> float | None:
    if not keywords:
        return None
    lower = (prediction or "").lower()
    return round(sum(k.lower() in lower for k in keywords) / len(keywords), 4)


def json_valid(prediction: str) -> float:
    try:
        json.loads(prediction)
        return 1.0
    except (json.JSONDecodeError, TypeError):
        return 0.0


def sentence_support(sentence: str, context: list[str]) -> float:
    """Share of a sentence's content words that appear in the best-matching context document."""
    target = set(words(sentence))
    if len(target) < 3:
        return 1.0          # "Great question!" or "Thanks!" is not a factual claim
    return max((len(target & set(words(doc))) / len(target) for doc in context), default=0.0)


def groundedness(prediction: str, context: list[str], threshold: float = 0.6) -> dict | None:
    """Claim-level check: each sentence of the answer must be supported by the context.

    Returns the share of supported sentences plus the unsupported ones, so a reviewer sees WHAT was made up.
    This lexical version is a fast first filter; the LLM judge's groundedness rubric catches paraphrases.
    """
    if not context:
        return None
    claims = sentences(prediction)
    if not claims:
        return {"score": 0.0, "unsupported": []}
    unsupported = [s for s in claims if sentence_support(s, context) < threshold]
    return {"score": round(1 - len(unsupported) / len(claims), 4), "unsupported": unsupported}
