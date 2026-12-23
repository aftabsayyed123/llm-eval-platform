# LLM Evaluation & Monitoring Platform

Measure LLM quality **before** release and watch it **after** release.

**▶ [Watch the 2:34 demo video](#demo-video)**: it plays right here on this page

- **Offline evals:** versioned datasets, deterministic metrics, claim-level groundedness, a rubric LLM judge **calibrated against human labels**, run comparisons with **paired-bootstrap confidence intervals**, and an HTML report.
- **CI quality gate:** a pull request fails if quality drops significantly or falls below a floor.
- **Production monitoring:** apps send traces (one decorator); the platform scores them online, exposes **Prometheus** metrics for a provisioned **Grafana** dashboard and alerts, and can forward traces to **Langfuse**.
- **Feedback loop:** thumbs-down answers are harvested into new test cases, so the next change is tested on real failures.

![Comparison report](docs/report.png)

## Demo video

https://github.com/user-attachments/assets/7a777f72-51e8-4c5e-92d7-76a2e1dc0022

**What you see (2:34, [download the file](docs/video/evalkit_demo.mp4)):** Measuring my SupportPilot agent before a release, blocking a bad release in the quality gate, then watching live answers after release.

| Time | What you see |
| --- | --- |
| 0:05 | Before release: SupportPilot is asked 21 known customer questions and every answer is scored |
| 0:23 | Groundedness is plain code (share of sentences backed by the knowledge base); a GPT-4o judge, calibrated on human labels, scores correctness |
| 0:28 | The quality gate: the same check every pull request must pass in CI |
| 0:32 | A simulated bad release: a version that adds friendly but invented promises |
| 0:57 | The gate blocks it: groundedness and judge scores dropped, and the drop is statistically significant |
| 1:07 | The HTML report: a metric is "worse" only if its 95% bootstrap interval excludes zero |
| 1:13 | …and it names the exact invented sentences |
| 1:23 | After release: customers chat with SupportPilot and every answer is sent to the platform |
| 1:49 | Each answer is scored live: groundedness, latency, cost, thumbs-down rate |
| 2:11 | Grafana: requests, spend, p95 latency and poorly-grounded answers per app, with alerts |

## The loop

```
          ┌──────────── datasets (JSONL, content-hashed) ◄──────── harvest thumbs-down traces
          ▼                                                                  ▲
  evalkit run ──► metrics + judge ──► compare (bootstrap CI) ──► gate (CI) ──┤
                                                                             │
  production app ──@traced──► POST /traces ──► online scores ──► /metrics ──► Prometheus ──► Grafana + alerts
                              POST /feedback ─────────────────────────────────┘
```

## Metrics

| Metric | Type | What it catches |
|---|---|---|
| `f1`, `keyword_recall` | deterministic | Missing facts versus the reference / required keywords |
| `groundedness` | deterministic, claim-level | Sentences not supported by the context, **listed by name** |
| `judge_correctness / groundedness / helpfulness` | LLM judge (rubric v1, JSON, validated) | Paraphrases, tone, partial answers |
| `latency_ms`, `latency_p95`, `cost_usd` | measured | Slow or expensive changes |

**Why calibrate the judge?** An LLM judge is a model too. `python -m evalkit calibrate` scores human-labelled answers and reports exact agreement, within-one agreement, **quadratic-weighted Cohen's kappa**, Spearman correlation and mean bias. The judge counts as trustworthy at κ ≥ 0.6. Disagreements are listed so you can fix the rubric. The bundled offline judge reaches κ ≈ 0.85, but it misses invented extras ("…and a 20% discount"), which is exactly why groundedness is a separate metric.

**Why bootstrap?** On 24 items, a 0.1 drop can be noise. The comparison calls a change *better* or *worse* only when the 95% paired-bootstrap interval of the difference excludes zero.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
python -m pytest -q                                                   # 24 tests, offline

python -m evalkit run --dataset datasets/support_qa.jsonl --target demo-extractive   # → run id A
python -m evalkit run --dataset datasets/support_qa.jsonl --target demo-chatty       # → run id B
python -m evalkit compare A B --html reports/compare.html
python -m evalkit gate B --baseline A                                 # exit 1: groundedness and judge dropped
python -m evalkit calibrate
```

`demo-chatty` is the same system with a habit of adding friendly but invented promises. The platform catches it: groundedness and judge scores drop significantly, the report names the invented sentences, and the gate fails.

To evaluate a real service, use the `http` target (`TARGET_URL`, `TARGET_API_KEY`, `TARGET_FIELD`), for example SupportPilot's `/answer` endpoint. With `OPENAI_API_KEY` set, the judge uses `JUDGE_MODEL` (default `gpt-4o`).

## Connecting SupportPilot

**Offline eval.** `scripts/import_supportpilot.py` turns SupportPilot's `eval_set.json` and knowledge files into
`datasets/supportpilot_qa.jsonl` (21 cases; answerable ones carry their knowledge sections as context).

```bash
export TARGET_URL=http://127.0.0.1:8000/answer TARGET_API_KEY=<SupportPilot key>
python -m evalkit run --dataset datasets/supportpilot_qa.jsonl --target http      # → run id
python -m evalkit gate latest --config gates_supportpilot.yml
```

**Live monitoring.** SupportPilot's `monitoring.py` sends every answered question (with the excerpts it used,
tokens and cost) to `POST /traces` when `EVALKIT_URL` and `EVALKIT_API_KEY` are set in its `.env`.
`GET /monitor/supportpilot` then shows groundedness, cost, latency and alerts.

## Monitoring stack

```bash
cp .env.example .env        # EVALKIT_API_KEY, POSTGRES_PASSWORD, GRAFANA_PASSWORD
docker compose up -d --build
EVALKIT_API_KEY=... python simulate_traffic.py --url http://127.0.0.1:8003 --minutes 10   # app label: supportpilot-simulated
# Grafana http://127.0.0.1:3000 → "LLM quality & cost"   Prometheus http://127.0.0.1:9090/alerts
```

Alerts (`monitoring/alerts.yml`) fire when more than 20% of answers are poorly grounded, p95 latency goes above 4 s, or spend goes above $5 in an hour. `GET /monitor/{app}` gives the same checks as JSON (groundedness, thumbs-down rate, p95, cost) for n8n or Slack alerts.

### Instrumenting an app

```python
from evalkit.sdk import traced

@traced(app="supportpilot", name="rag_answer", model="gpt-4o-mini", prompt_version="v3")
def answer(question: str) -> dict:
    ...
    return {"output": reply, "context": [chunk.text for chunk in chunks], "usage": usage}
```

The trace is sent in a background thread with a 2-second timeout, so monitoring can never slow down or break the product. Ingestion is idempotent on the trace id, so retries don't double count.

## API

| Method | Path | |
|---|---|---|
| POST | `/traces` | ingest a production call (API key) → online groundedness |
| POST | `/feedback` | +1 / -1 on a trace |
| GET | `/metrics` | Prometheus |
| GET | `/monitor/{app}?hours=24` | rolling health + alerts |
| GET | `/runs`, `/runs/{id}`, `/compare?baseline=&candidate=` | eval results |

## Layout

```
evalkit/  datasets · metrics · judge · calibration · stats · runner · compare · gate · report
          store (SQLAlchemy: runs, results, traces, feedback) · api · monitor · exporters (Langfuse) · sdk · feedback
datasets/ support_qa.jsonl (24 cases) · judge_labels.jsonl (30 labelled answers)
monitoring/ prometheus.yml · alerts.yml · grafana provisioning + dashboard
gates.yml · simulate_traffic.py · .github/workflows/ci.yml (tests + quality-gate job with HTML report artifact)
```

## Honest limits

- The human labels in `judge_labels.jsonl` are illustrative. Replace them with labels from your own reviewers before trusting a judge.
- Lexical groundedness misses paraphrased support and paraphrased hallucinations; the LLM judge's groundedness score covers that, at a cost.
- Prometheus counters live in the API process. Run one API replica, or use the multiprocess mode of `prometheus_client`.

## Demo video (automatic)
`demo/record_demo.py` drives Chrome through the whole story and saves an MP4 with captions; the commands shown are
really executed: a real SupportPilot evaluation and quality gate → a simulated bad release blocked by the gate →
the comparison report naming the invented sentences → live questions in SupportPilot → the live health check →
the Grafana dashboard (with a few minutes of simulated traffic, labelled `supportpilot-simulated`).

```bash
pip install playwright imageio-ffmpeg
python demo/record_demo.py --pace 1.3      # → demo/output/evalkit_demo.mp4 + timeline.txt (voice-over script)
```
