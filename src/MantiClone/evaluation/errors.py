"""Error taxonomy for answer-eval result rows (the `problems` list written by eval/run_answer_eval.py), plus manual
labels for errors the automatic checks cannot see."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

PRIORITY = ["technical_failure", "unsupported_answer", "false_negative", "incomplete_answer", "wrong_status", "content_error", "citation_invalid",
            "citation_miss", "citation_budget", "other"]


def problem_label(problem: str, status: str) -> str:
    if problem.startswith("status "):
        if status == "failed":
            return "technical_failure"  # the pipeline broke: neither a wrong abstention nor a wrong answer
        wants_answer = problem.split("expected one of ", 1)[-1].startswith("['answered'")
        if status in ("insufficient_evidence", "needs_clarification") and wants_answer:
            return "false_negative"  # abstained although the manual answers
        if status == "partial" and wants_answer:
            return "incomplete_answer"
        if status == "answered":
            return "unsupported_answer"  # answered where it should abstain, clarify or escalate
        return "wrong_status"
    if problem.startswith(("answer lacks", "answer contains")):
        return "content_error"
    if "citations, budget is" in problem:
        return "citation_budget"
    if problem.startswith("citation "):
        return "citation_invalid"
    if problem.startswith("cites "):
        return "citation_miss"
    return "other"


def labels(row: dict) -> list[str]:
    found = {problem_label(p, row.get("status", "")) for p in row.get("problems") or []}
    return sorted(found, key=PRIORITY.index)


def set_name(path: Path) -> str:
    """eval/results/heldout2_set_answers_v3.jsonl -> heldout2_set; answers_v3.jsonl -> answer_set."""
    return path.name.split("_answers")[0] if "_answers" in path.name else "answer_set"


def load_manual(path: Path) -> dict[tuple[str, str], dict]:
    if not path.exists():
        return {}
    items = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return {(i["set"], i["id"]): i for i in items}


def analyse(result_files: list[Path], manual: dict[tuple[str, str], dict]) -> dict:
    auto, manual_found, rows_total, flagged = Counter(), Counter(), 0, []
    for path in result_files:
        sname = set_name(path)
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            rows_total += 1
            found = labels(row)
            for lab in found:
                auto[lab] += 1
            m = manual.get((sname, row["id"]))
            if m:
                manual_found[m["label"]] += 1
                if not found:
                    flagged.append(f"{sname}/{row['id']}: {m['label']} - {m['note']}")
            if found:
                flagged.append(f"{sname}/{row['id']}: {', '.join(found)} (automatic)")
    return {"rows": rows_total, "automatic": dict(auto), "manual": dict(manual_found), "flagged": flagged}
