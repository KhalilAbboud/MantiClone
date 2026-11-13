"""End-to-end answer eval (real model: slow).
Usage: python eval/run_answer_eval.py [--set answer_set|heldout_set] [--only Q05,H01] [--timeout 900] [--no-judge]"""
import argparse
import json
import time
from pathlib import Path

from MantiClone.agent.graph import run_agent
from MantiClone.agent.runtime import build_agent
from MantiClone.evaluation.scoring import score_answer
from MantiClone.generation.citations import check_citations
from MantiClone.ingest.load import connect


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="answer_set", help="answer_set (dev) or heldout_set (never used to tune prompts)")
    ap.add_argument("--only", default="")
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--no-judge", action="store_true")
    args = ap.parse_args()
    items_path = Path(__file__).with_name(f"{args.set}.jsonl")
    items = [json.loads(l) for l in items_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.only:
        items = [i for i in items if i["id"] in args.only.split(",")]

    rows = []
    with connect() as conn:
        graph, prompt, model = build_agent(conn, args.timeout, judge=not args.no_judge)
        for item in items:
            t0 = time.time()
            out = run_agent(graph, item["question"], {"id": "eval", "groups": ["maintenance"]})
            final = out["final"]
            problems = score_answer(item, final, check_citations(final, out.get("evidence", [])))
            rows.append({"id": item["id"], "category": item.get("category"), "question": item["question"],
                         "passed": not problems, "problems": problems,
                         "status": final.status, "answer": final.answer,
                         "citations": [c.element_id for c in final.citations], "uncertainties": final.uncertainties,
                         "evidence": [e.element_id for e in out.get("evidence", [])],
                         "judge_notes": out.get("judge_notes", []), "trace": out["trace"],
                         "llm_calls": out["llm_calls"], "seconds": round(time.time() - t0), "prompt": prompt["version"],
                         "model": model})
            r = rows[-1]
            print(f"{r['id']:<4} {'PASS' if r['passed'] else 'FAIL'}  {r['status']:<21} cites={r['citations']} "
                  f"calls={r['llm_calls']} {r['seconds']}s" + "".join(f"\n       ! {p}" for p in problems), flush=True)
            print(f"       {final.answer[:300]}")
            for u in final.uncertainties:
                print(f"       ? {u[:300]}")
            for n in out.get("judge_notes", []):
                print(f"       ~ {n[:200]}")
    Path("eval/results").mkdir(parents=True, exist_ok=True)
    prefix = "" if args.set == "answer_set" else f"{args.set}_"
    partial = "_partial" if args.only else ""  # a partial run must never overwrite a full one
    out_path = Path(f"eval/results/{prefix}answers_{prompt['version']}{'' if args.no_judge else '_judge'}{partial}.jsonl")
    out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    by_cat: dict[str, list[bool]] = {}
    for r in rows:
        by_cat.setdefault(r["category"] or "-", []).append(r["passed"])
    print("\n" + " | ".join(f"{c} {sum(v)}/{len(v)}" for c, v in sorted(by_cat.items())))
    print(f"{sum(r['passed'] for r in rows)}/{len(rows)} passed | full answers in {out_path}")


if __name__ == "__main__":
    main()
