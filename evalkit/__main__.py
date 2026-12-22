"""python -m evalkit <command>"""
import argparse
import json
import sys
from pathlib import Path

from evalkit.calibration import calibrate
from evalkit.compare import compare_runs
from evalkit.datasets import load_dataset
from evalkit.feedback import harvest
from evalkit.gate import check_gate
from evalkit.report import comparison_html
from evalkit.runner import run_eval
from evalkit.store import get_run, make_session
from evalkit.targets import TARGETS


def resolve(session, ref: str | None) -> str | None:
    """Lets you type 'latest' or 'previous' (newest runs first) instead of copying a run id."""
    if ref not in ("latest", "previous"):
        return ref
    from sqlalchemy import select
    from evalkit.store import Run
    ids = session.scalars(select(Run.id).order_by(Run.created_at.desc()).limit(2)).all()
    index = 0 if ref == "latest" else 1
    if len(ids) <= index:
        raise SystemExit(f"No '{ref}' run yet: run an evaluation first")
    return ids[index]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="evalkit")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run", help="run a dataset against a target")
    p.add_argument("--dataset", required=True)
    p.add_argument("--target", required=True, choices=sorted(TARGETS))
    p.add_argument("--workers", type=int, default=4)
    p = sub.add_parser("compare", help="baseline vs candidate (run ids, or 'previous' and 'latest')")
    p.add_argument("baseline")
    p.add_argument("candidate")
    p.add_argument("--html", help="write an HTML report here")
    p = sub.add_parser("gate", help="exit 1 if quality gates fail")
    p.add_argument("candidate", help="a run id, or 'latest'")
    p.add_argument("--config", default="gates.yml")
    p.add_argument("--baseline")
    p = sub.add_parser("calibrate", help="judge vs human labels")
    p.add_argument("--labels", default="datasets/judge_labels.jsonl")
    p.add_argument("--criterion", default="correctness")
    p = sub.add_parser("harvest", help="turn thumbs-down traces into dataset candidates")
    p.add_argument("--out", default="datasets/candidates.jsonl")
    args = parser.parse_args(argv)
    Session = make_session()

    with Session() as session:
        if args.command == "run":
            dataset = load_dataset(args.dataset)
            run = run_eval(session, dataset, args.target, TARGETS[args.target], args.workers)
            s = run.summary
            print(f"run {run.id}  dataset {dataset.name}@{dataset.version}  target {args.target}")
            for name in ("judge_overall", "groundedness", "f1", "keyword_recall", "latency_ms", "cost_usd"):
                print(f"  {name:16} {s[name]['mean']}  ci95 {s[name]['ci95']}")
            print(f"  errors           {s['errors']}/{s['items']}")
        elif args.command == "compare":
            args.baseline, args.candidate = resolve(session, args.baseline), resolve(session, args.candidate)
            result = compare_runs(session, args.baseline, args.candidate)
            for name, m in result["metrics"].items():
                print(f"  {name:20} delta {m['delta']}  ci {m['ci']}  significant {m['significant']}")
            print(f"  win/tie/loss {result['win_tie_loss']}")
            if args.html:
                html = comparison_html(result, get_run(session, args.baseline).summary, get_run(session, args.candidate).summary)
                Path(args.html).write_text(html, encoding="utf-8")
                print(f"  report → {args.html}")
        elif args.command == "gate":
            args.candidate, args.baseline = resolve(session, args.candidate), resolve(session, args.baseline)
            failures = check_gate(session, args.candidate, args.config, args.baseline)
            for failure in failures:
                print(f"FAIL  {failure}")
            print("Quality gate passed" if not failures else f"Quality gate failed ({len(failures)})")
            return 1 if failures else 0
        elif args.command == "calibrate":
            print(json.dumps(calibrate(args.labels, args.criterion), indent=2))
        elif args.command == "harvest":
            print(f"{harvest(session, args.out)} new candidates written to {args.out}")
    return 0


if __name__ == "__main__":
    # Read .env only when run from the command line (tests call main() directly and stay offline).
    from dotenv import load_dotenv
    load_dotenv()
    try:
        sys.exit(main())
    except ValueError as error:          # e.g. unknown run id, or runs that can't be compared fairly
        sys.exit(f"evalkit: {error}")
