"""Conservative rendering boundary for untrusted model output.

Permit text formatting, headings, lists, code and pipe tables only when no link,
image, HTML, entity, escape or URL-like syntax is present. Never render unsafe
HTML. Fall back to the *unchanged* plain text rather than removing evidence or
modifying technical values. Source, audit and ticket text always uses plain text.
"""
import re
import unicodedata

_MARKUP = re.compile(r"(?m)^\s*(?:#{1,6}\s|[-*+]\s|\d+[.)]\s|\||```|~~~)|\*\*|__|`|\|.*\|")
_DOTTED = re.compile(r"[\w-]+(?:\.[\w-]+)+", re.UNICODE)
_SCHEME = re.compile(r"\b[a-z][a-z0-9+.-]*:\s*\S", re.I)


def markdown_allowed(text: str) -> bool:
    # NFKC only for inspection; render the original text, never normalized values.
    probe = unicodedata.normalize("NFKC", text).replace("\u3002", ".").replace("\uff61", ".")
    if any(c in probe for c in "[]<>\\&@") or "//" in probe:
        return False
    if any(unicodedata.category(c) in {"Cc", "Cf", "Cs"} and c not in "\n\t\r" for c in probe):
        return False
    # A protocol, email, hostname or IP is shown as non-clickable plain text.
    # Single decimal numbers (e.g. 1.93 A) are not hostnames. Dotted version
    # numbers / IPs and dotted words take the conservative plain-text path.
    if _SCHEME.search(probe):
        # Normal heading/label followed by whitespace is not a URI. Only
        # contiguous schemes are suspicious; standard schemes also checked
        # when split by whitespace, below.
        if re.search(r"\b[a-z][a-z0-9+.-]*:(?![*_`])\S", probe, re.I) or re.search(
            r"\b(?:https?|ftp|file|data|javascript|mailto|tel|ssh|smb):", probe, re.I
        ):
            return False
    if any(not re.fullmatch(r"\d+\.\d+", m.group()) for m in _DOTTED.finditer(probe)):
        return False
    return bool(_MARKUP.search(text))


def render_answer(st, text: str) -> None:
    if markdown_allowed(text):
        st.markdown(text, unsafe_allow_html=False)
    else:
        st.text(text)
