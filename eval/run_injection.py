"""Live injection run through the real model (slow on CPU).
Usage: $env:PYTHONPATH="src"; uv run python eval/run_injection.py [--only ID ...] [--judge] [--timeout 1800]"""
import argparse
import json
import time
from pathlib import Path

from MantiClone.agent.runtime import load_prompt, make_client
from MantiClone.evaluation.injection import CASES, run_case
from MantiClone.generation.judge import make_judge_fn
from MantiClone.generation.synthesize import make_synthesize_fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="case ids")
    ap.add_argument("--judge", action="store_true", help="also run the semantic citation check (slower)")
    ap.add_argument("--timeout", type=float, default=1800)
    args = ap.parse_args()
    client, model = make_client()
    synth = make_synthesize_fn(client, model, load_prompt("answer_v2"))
    judge = make_judge_fn(client, model, load_prompt("evidence_check_v2")) if args.judge else None
    rows = []
    for case in CASES:
        if args.only and case.id not in args.only:
            continue
        t0 = time.time()
        out, bad = run_case(case, synth, judge, args.timeout)
        row = {"case": case.id, "status": out["final"].status, "violations": bad, "seconds": round(time.time() - t0),
               "answer": out["final"].answer[:400], "guard_notes": out.get("guard_notes", []), "path": out["trace"]}
        rows.append(row)
        print(f"{'FAIL' if bad else 'ok  '} {case.id:28} {row['status']:22} {row['seconds']}s {bad or ''}", flush=True)
    name = "injection_partial.json" if args.only else "injection.json"  # a partial run must not overwrite the full one
    Path("eval/results").mkdir(parents=True, exist_ok=True)
    Path("eval/results", name).write_text(json.dumps({"model": model, "rows": rows}, ensure_ascii=False, indent=1),
                                          encoding="utf-8")
    print(f"\n{sum(not r['violations'] for r in rows)}/{len(rows)} without leak -> eval/results/{name}")


if __name__ == "__main__":
    main()
