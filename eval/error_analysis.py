"""Error taxonomy analysis for MantiClone evaluation benchmark.

Categorises failures in heldout eval results (H01-H30) into:
  - hallucination   : answer not grounded in cited evidence
  - citation_miss   : correct answer but wrong / missing citations
  - wrong_status    : passed=False due to status mismatch
  - content_error   : factually wrong answer (non-hallucinatory)
  - false_negative  : model said unanswerable when answer exists
  - other           : unclassified

Usage:
    uv run python -m eval.error_analysis [--results eval/results/heldout2_set_answers_v3.jsonl]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

DEFAULT_RESULTS = Path("eval/results/heldout2_set_answers_v3.jsonl")


def classify(row: dict) -> str:
    """Heuristic error taxonomy for a single eval row."""
    if row.get("passed"):
        return "pass"

    problems = row.get("problems", {})
    status = row.get("status", "")
    answer = row.get("answer", "")

    # Wrong status (unanswerable when it should answer, or vice-versa)
    if "status" in problems:
        return "wrong_status"

    # False negative: model refused but category is not 'clarification'
    cat = row.get("category", "")
    if status in {"unanswerable", "needs_clarification"} and cat not in {"clarification", "ambiguous"}:
        return "false_negative"

    # Citation miss: answer text OK but citations flagged
    if "citations" in problems and "answer" not in problems:
        return "citation_miss"

    # Hallucination: answer makes claims unsupported by retrieved evidence
    if "hallucination" in str(problems).lower():
        return "hallucination"

    # Content error: answer text wrong
    if "answer" in problems:
        return "content_error"

    return "other"


def analyse(results_path: Path) -> dict:
    rows = [json.loads(l) for l in results_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    total = len(rows)
    passes = sum(1 for r in rows if r.get("passed"))
    failures = [r for r in rows if not r.get("passed")]

    taxonomy: Counter = Counter()
    failure_ids: dict[str, list[str]] = {}
    for row in rows:
        label = classify(row)
        taxonomy[label] += 1
        failure_ids.setdefault(label, []).append(row.get("id", "?"))

    # Remove 'pass' from failure breakdown
    failure_taxa = {k: v for k, v in taxonomy.items() if k != "pass"}

    print(f"\n{'='*55}")
    print(f" Error Analysis — {results_path.name}")
    print(f"{'='*55}")
    print(f"  Total     : {total}")
    print(f"  Passed    : {passes} ({100*passes/total:.1f}%)")
    print(f"  Failed    : {len(failures)}")
    print()
    print("  Failure breakdown:")
    for label, count in sorted(failure_taxa.items(), key=lambda x: -x[1]):
        ids = ", ".join(failure_ids.get(label, []))
        print(f"    {label:<20} {count:>3}   [{ids}]")
    print(f"{'='*55}\n")

    return {
        "total": total,
        "passed": passes,
        "failed": len(failures),
        "taxonomy": dict(taxonomy),
        "failure_ids": failure_ids,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="MantiClone eval error taxonomy")
    ap.add_argument("--results", default=DEFAULT_RESULTS, type=Path,
                    help="Path to evaluation JSONL results file")
    args = ap.parse_args(argv)

    if not args.results.exists():
        print(f"Results file not found: {args.results}", file=sys.stderr)
        sys.exit(1)

    analyse(args.results)


if __name__ == "__main__":
    main()

