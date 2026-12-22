"""Send realistic fake production traffic to the API so the Grafana dashboard has something to show.

python simulate_traffic.py --url http://127.0.0.1:8003 --minutes 10
"""
import argparse
import os
import random
import time
import uuid

import httpx

from evalkit.datasets import load_dataset

INVENTED = "We will also give you a 20% discount on your next order."


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8003")
    parser.add_argument("--minutes", type=float, default=5)
    parser.add_argument("--bad-share", type=float, default=0.15, help="share of hallucinated answers")
    parser.add_argument("--app", default="supportpilot-simulated",
                        help="app label on the dashboard (kept separate from real SupportPilot traffic)")
    args = parser.parse_args()
    items = load_dataset("datasets/support_qa.jsonl").items
    headers = {"X-API-Key": os.environ["EVALKIT_API_KEY"]}
    end = time.time() + args.minutes * 60
    sent = 0
    while time.time() < end:
        item = random.choice(items)
        bad = random.random() < args.bad_share
        output = item.reference + (" " + INVENTED if bad else "")
        trace_id = uuid.uuid4().hex
        httpx.post(f"{args.url}/traces", headers=headers, timeout=5, json={
            "id": trace_id, "app": args.app, "name": "rag_answer", "model": random.choice(["gpt-4o-mini", "gpt-4o"]),
            "input": item.input, "output": output, "context": item.context,
            "latency_ms": random.lognormvariate(6.5, 0.5), "input_tokens": random.randint(300, 900),
            "output_tokens": random.randint(40, 160), "cost_usd": random.uniform(0.0001, 0.002)})
        if random.random() < 0.2:
            httpx.post(f"{args.url}/feedback", headers=headers, timeout=5,
                       json={"trace_id": trace_id, "rating": -1 if bad or random.random() < 0.1 else 1})
        sent += 1
        time.sleep(random.uniform(0.2, 1.0))
    print(f"sent {sent} traces")


if __name__ == "__main__":
    main()
