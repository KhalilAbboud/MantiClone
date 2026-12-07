"""Analyze saved text runs without database access or API requests."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean

from MantiClone.evaluation.coverage import diagnose
from MantiClone.evaluation.benchmark import rows_from


def report(directory, *, failures_only=False):
    path = Path(directory) / "rows.jsonl"
    if not path.is_file():
        raise FileNotFoundError(path)
    rows = rows_from(path)
    report_rows = []
    for row in rows:
        if row.get("category") != "text" or row.get("skipped"):
            continue
        report_rows.append({"id": row["id"], "difficulty": row.get("difficulty"),
                            "auto_pass": row.get("auto_pass"), "status": row.get("status"),
                            "retrieval_profile_used": row.get("retrieval_profile_used"),
                            "problems": row.get("problems", []), "coverage": diagnose(row)})
    result = {"directory": str(directory), "cases": len(report_rows), "by_difficulty": {},
              "effective_retrieval_profiles": dict(Counter(r["retrieval_profile_used"] or "not_recorded"
                                                          for r in report_rows))}
    for difficulty in sorted({r["difficulty"] or "unknown" for r in report_rows} | {"all"}):
        subset = [r for r in report_rows if difficulty == "all" or (r["difficulty"] or "unknown") == difficulty]
        coverage = [r["coverage"] for r in subset if r["coverage"] is not None]
        result["by_difficulty"][difficulty] = {"cases": len(subset), "diagnosed": len(coverage),
            **{metric: mean(vals) if (vals := [c[metric] for c in coverage if c[metric] is not None]) else None
               for metric in ("candidate_coverage", "packet_coverage", "cited_coverage")}}
    result["rows"] = [r for r in report_rows if not r["auto_pass"]] if failures_only else report_rows
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path)
    parser.add_argument("--failures-only", action="store_true", help="omit passing cases from the detail, not the aggregates")
    args = parser.parse_args()
    for directory in args.directories:
        print(json.dumps(report(directory, failures_only=args.failures_only), indent=2, ensure_ascii=False))
