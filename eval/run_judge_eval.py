"""Measures the judge itself on labelled cases built from the manual (real model: slow).
Usage: python eval/run_judge_eval.py [--only J1,J3]"""
import argparse
import json
import os
import time
from pathlib import Path

from MantiClone.agent.runtime import load_prompt, make_client
from MantiClone.generation.judge import JudgeFailed, make_judge_fn
from MantiClone.generation.schema import AnswerOut, Citation
from MantiClone.ingest.load import connect
from MantiClone.retrieval.evidence import select_evidence

CASES = Path(__file__).with_name("judge_set.jsonl")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    cases = [json.loads(l) for l in CASES.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.only:
        cases = [c for c in cases if c["id"] in args.only.split(",")]
    client, model = make_client()
    version = os.environ.get("JUDGE_PROMPT", "v2")
    judge = make_judge_fn(client, model, load_prompt(f"evidence_check_{version}"))

    right_cit = total_cit = right_claims = 0
    rows = []
    with connect() as conn:
        for c in cases:
            evidence = select_evidence(conn, c["cites"], k=len(c["cites"]), max_items=len(c["cites"]))
            found = {e.element_id: e for e in evidence}
            citations = [Citation(document_id=found[i].document_id, page=found[i].page, element_id=i) for i in c["cites"]]
            draft = AnswerOut(status="answered", answer=c["answer"], citations=citations)
            t0 = time.time()
            try:
                out = judge(draft, evidence)
            except JudgeFailed as e:  # a failure is a result, not a reason to stop the whole eval
                total_cit += len(c["expect_supports"])
                rows.append({"id": c["id"], "failed": str(e)})
                print(f"{c['id']}  FAIL {c['note']} ({time.time() - t0:.0f}s)\n     {e}")
                continue
            got = {v.element_id: v.supports for v in out.verdicts}
            cit_ok = {i: got.get(i, False) == want for i, want in c["expect_supports"].items()}
            claims_ok = bool(out.unsupported_claims) == c["expect_unsupported_claims"]
            right_cit += sum(cit_ok.values())
            total_cit += len(cit_ok)
            right_claims += claims_ok
            rows.append({"id": c["id"], "citations_right": cit_ok, "claims_flag_right": claims_ok,
                         "verdicts": [v.model_dump() for v in out.verdicts], "unsupported_claims": out.unsupported_claims})
            print(f"{c['id']}  {'OK  ' if all(cit_ok.values()) and claims_ok else 'MISS'} {c['note']} ({time.time() - t0:.0f}s)")
            for v in out.verdicts:
                print(f"     {v.element_id}: supports={v.supports}  (expected {c['expect_supports'].get(v.element_id)})  {v.reason}")
            print(f"     unsupported_claims={out.unsupported_claims}  (expected flagged: {c['expect_unsupported_claims']})")
    Path("eval/results").mkdir(parents=True, exist_ok=True)
    Path(f"eval/results/judge_{version}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    print(f"\ncitation verdicts right: {right_cit}/{total_cit} | unsupported-claim flag right: {right_claims}/{len(cases)}")


if __name__ == "__main__":
    main()
