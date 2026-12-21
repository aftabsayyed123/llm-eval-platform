import os
import secrets
import uuid
from contextlib import asynccontextmanager

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field
from sqlalchemy import select

from evalkit.compare import compare_runs
from evalkit.exporters import export_langfuse
from evalkit.metrics import groundedness
from evalkit.monitor import FEEDBACK, REGISTRY, health_summary, observe
from evalkit.store import Feedback, Run, Trace, make_session, results_for


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.sessionmaker = make_session()
    yield


app = FastAPI(title="LLM Eval & Monitoring", version="1.0.0", lifespan=lifespan)


def db(request: Request):
    with request.app.state.sessionmaker() as session:
        yield session


def api_key(x_api_key: str | None = Header(default=None)):
    expected = os.getenv("EVALKIT_API_KEY")
    if not expected:
        raise HTTPException(500, "Server is missing EVALKIT_API_KEY")
    if not x_api_key or not secrets.compare_digest(x_api_key, expected):
        raise HTTPException(401, "Invalid or missing API key")


class TraceIn(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex, pattern=r"^[\w-]{8,64}$")
    app: str = Field(pattern=r"^[a-z0-9_-]{2,60}$")
    name: str = Field(max_length=80)
    model: str = Field(max_length=60)
    prompt_version: str = Field(default="", max_length=40)
    input: str = Field(max_length=20000)
    output: str = Field(max_length=20000)
    context: list[str] = Field(default_factory=list, max_length=20)
    latency_ms: float = Field(ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0)


class FeedbackIn(BaseModel):
    trace_id: str = Field(pattern=r"^[\w-]{8,64}$")
    rating: int = Field(ge=-1, le=1)
    comment: str = Field(default="", max_length=1000)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/traces", status_code=201, dependencies=[Depends(api_key)])
def ingest_trace(body: TraceIn, background: BackgroundTasks, session=Depends(db)):
    if session.get(Trace, body.id):
        return {"id": body.id, "duplicate": True}           # idempotent: retries don't double count
    grounded = groundedness(body.output, body.context)
    trace = Trace(**body.model_dump(), online_scores={"groundedness": grounded["score"] if grounded else None,
                                                      "unsupported": grounded["unsupported"] if grounded else []})
    session.add(trace)
    session.commit()
    observe(trace)
    background.add_task(export_langfuse, trace)
    return {"id": trace.id, "online_scores": trace.online_scores}


@app.post("/feedback", status_code=201, dependencies=[Depends(api_key)])
def add_feedback(body: FeedbackIn, session=Depends(db)):
    trace = session.get(Trace, body.trace_id)
    if trace is None:
        raise HTTPException(404, "Trace not found")
    session.add(Feedback(**body.model_dump()))
    session.commit()
    FEEDBACK.labels(trace.app, "up" if body.rating > 0 else "down" if body.rating < 0 else "neutral").inc()
    return {"ok": True}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)


@app.get("/monitor/{app_name}", dependencies=[Depends(api_key)])
def monitor(app_name: str, hours: int = 24, session=Depends(db)):
    return health_summary(session, app_name, min(hours, 24 * 30))


@app.get("/runs", dependencies=[Depends(api_key)])
def list_runs(session=Depends(db)):
    runs = session.scalars(select(Run).order_by(Run.created_at.desc()).limit(50)).all()
    return {"runs": [{"id": r.id, "dataset": r.dataset, "version": r.dataset_version, "target": r.target,
                      "judge": r.judge, "git_sha": r.git_sha, "created_at": r.created_at.isoformat(),
                      "judge_overall": (r.summary.get("judge_overall") or {}).get("mean"),
                      "groundedness": (r.summary.get("groundedness") or {}).get("mean")} for r in runs]}


@app.get("/runs/{run_id}", dependencies=[Depends(api_key)])
def get_run(run_id: str, session=Depends(db)):
    run = session.get(Run, run_id)
    if run is None:
        raise HTTPException(404, "Run not found")
    return {"id": run.id, "summary": run.summary, "target": run.target, "dataset": run.dataset,
            "results": [{"item_id": r.item_id, "output": r.output, "metrics": r.metrics, "error": r.error}
                        for r in results_for(session, run_id)]}


@app.get("/compare", dependencies=[Depends(api_key)])
def compare(baseline: str, candidate: str, session=Depends(db)):
    try:
        return compare_runs(session, baseline, candidate)
    except ValueError as error:
        raise HTTPException(422, str(error))
