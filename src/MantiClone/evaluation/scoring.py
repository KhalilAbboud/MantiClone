from MantiClone.generation.citations import CitationCheck
from MantiClone.generation.schema import AnswerOut


def score_answer(item: dict, final: AnswerOut, checks: list[CitationCheck]) -> list[str]:
    """Returns the reasons the answer fails; an empty list means it passes.
    Item keys: expected_status (list), cite_any (element ids), cite_pages (pages): the last two apply to answers."""
    problems = []
    if final.status not in item["expected_status"]:
        problems.append(f"status {final.status!r}, expected one of {item['expected_status']}")
    problems += [f"citation {c.citation.element_id}: {c.reason}" for c in checks if not c.ok]
    cited = {c.element_id for c in final.citations}
    if final.status == "answered" and item.get("cite_any") and not cited & set(item["cite_any"]):
        problems.append(f"cites {sorted(cited)}, expected at least one of {item['cite_any']}")
    pages = {c.page for c in final.citations}
    if final.status == "answered" and item.get("cite_pages") and not pages & set(item["cite_pages"]):
        problems.append(f"cites pages {sorted(pages)}, expected at least one of {item['cite_pages']}")
    return problems
