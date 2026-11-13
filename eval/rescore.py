"""Re-scores saved answers with the CURRENT content checks, no model call.
Usage: python eval/rescore.py heldout_set eval/results/heldout_set_answers_v2.jsonl"""
import json
import sys
from pathlib import Path

from MantiClone.evaluation.scoring import content_problems

name, results = sys.argv[1], Path(sys.argv[2])
items = {i["id"]: i for i in map(json.loads, [l for l in Path(__file__).with_name(f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()])}
rows = [json.loads(l) for l in results.read_text(encoding="utf-8").splitlines() if l.strip()]
bad = 0
for r in rows:
    p = content_problems(items[r["id"]], r["status"], r["answer"], len(r["citations"]))
    bad += bool(p)
    print(f"{r['id']:<4} {'FAIL' if p else 'ok  '} {r['status']:<21}" + "".join(f"\n       ! {x}" for x in p))
print(f"\n{len(rows) - bad}/{len(rows)} pass the content checks (status/citation checks are unchanged)")
