from MantiClone.generation.citations import CitationCheck
from MantiClone.generation.schema import AnswerOut
from MantiClone.retrieval.search import normalize


def content_problems(item: dict, status: str, answer: str, n_cites: int) -> list[str]:
    """Content checks for answered items, accent- and case-insensitive.
    must_include: list of groups, each group a list of alternatives (one must appear); must_not_include: forbidden
    phrases; max_cites: citation budget (answers that cite everything retrieved are not precise)."""
    if status not in ("answered", "partial"):
        return []
    text, problems = normalize(answer), []
    for group in item.get("must_include", []):
        alts = [group] if isinstance(group, str) else group
        if not any(normalize(a) in text for a in alts):
            problems.append(f"answer lacks one of {alts}")
    problems += [f"answer contains {b!r}" for b in item.get("must_not_include", []) if normalize(b) in text]
    if item.get("max_cites") is not None and n_cites > item["max_cites"]:
        problems.append(f"{n_cites} citations, budget is {item['max_cites']}")
    return problems


def score_answer(item: dict, final: AnswerOut, checks: list[CitationCheck]) -> list[str]:
    """Returns the reasons the answer fails; an empty list means it passes.
    Item keys: expected_status (list), cite_any (element ids), cite_pages (pages), must_include, must_not_include,
    max_cites; all but expected_status apply to answers."""
    problems = []
    if final.status not in item["expected_status"]:
        problems.append(f"status {final.status!r}, expected one of {item['expected_status']}")
    problems += [f"citation {c.citation.element_id}: {c.reason}" for c in checks if not c.ok]
    cited = {c.element_id for c in final.citations}
    if final.status in ("answered", "partial") and item.get("cite_any") and not cited & set(item["cite_any"]):
        problems.append(f"cites {sorted(cited)}, expected at least one of {item['cite_any']}")
    pages = {c.page for c in final.citations}
    if final.status in ("answered", "partial") and item.get("cite_pages") and not pages & set(item["cite_pages"]):
        problems.append(f"cites pages {sorted(pages)}, expected at least one of {item['cite_pages']}")
    return problems + content_problems(item, final.status, final.answer, len(final.citations))
