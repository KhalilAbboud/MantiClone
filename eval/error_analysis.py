"""Error taxonomy over saved answer-eval results.
Usage: $env:PYTHONPATH="src"; uv run python eval/error_analysis.py [--results f1 f2 ...] [--labels eval/manual_labels.jsonl]
Default: every result file of the v3 runs that exists."""
import argparse
import json
from pathlib import Path

from MantiClone.evaluation.errors import analyse, load_manual

DEFAULTS = ["answers_v3.jsonl", "heldout_set_answers_v3.jsonl", "heldout2_set_answers_v3.jsonl"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="*", type=Path)
    ap.add_argument("--labels", type=Path, default=Path(__file__).with_name("manual_labels.jsonl"))
    args = ap.parse_args()
    files = args.results or [p for p in (Path("eval/results") / n for n in DEFAULTS) if p.exists()]
    if not files:
        raise SystemExit("no result files found")
    report = analyse(files, load_manual(args.labels))
    print(f"{report['rows']} answers from {len(files)} files")
    print("automatic failures:", report["automatic"] or "none")
    print("manual labels (errors the automatic checks miss):", report["manual"] or "none")
    print("\n".join(f"  {line}" for line in report["flagged"]))
    Path("eval/results").mkdir(parents=True, exist_ok=True)
    Path("eval/results/error_analysis.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
