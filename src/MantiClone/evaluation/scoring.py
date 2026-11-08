"""Automatic checks for one answered question. Whether the answer is actually *right* stays a human review."""
from MantiClone.generation.citations import CitationCheck
from MantiClone.generation.schema import AnswerOut


def score_answer(item: dict, final: AnswerOut, checks: list[CitationCheck]) -> list[str]:
    """Returns the reasons the answer fails; an empty list means it passes."""
    problems = []
    if final.status not in item["expected_status"]:
        problems.append(f"status {final.status!r}, expected one of {item['expected_status']}")
    problems += [f"citation {c.citation.element_id}: {c.reason}" for c in checks if not c.ok]
    cited = {c.element_id for c in final.citations}
    if final.status == "answered" and item.get("cite_any") and not cited & set(item["cite_any"]):
        problems.append(f"cites {sorted(cited)}, expected at least one of {item['cite_any']}")
    return problems
