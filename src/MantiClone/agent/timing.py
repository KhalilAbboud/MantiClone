"""Per-call model timings, from Ollama's own counters (durations are in nanoseconds): where does the time go?"""
from contextlib import contextmanager
from contextvars import ContextVar

_calls: ContextVar[list | None] = ContextVar("model_calls", default=None)


@contextmanager
def collect():
    """Everything a client wrapped by TimedClient does inside this block (same thread or a copied context) is listed."""
    calls: list[dict] = []
    token = _calls.set(calls)
    try:
        yield calls
    finally:
        _calls.reset(token)


def record(res, images: bool = False) -> None:
    calls = _calls.get()
    if calls is None:
        return
    g = lambda k: getattr(res, k, None) or 0
    calls.append({"images": images, "prompt_tokens": g("prompt_eval_count"), "prompt_s": g("prompt_eval_duration") / 1e9,
                  "gen_tokens": g("eval_count"), "gen_s": g("eval_duration") / 1e9, "load_s": g("load_duration") / 1e9,
                  "total_s": g("total_duration") / 1e9})


class TimedClient:
    """Same interface as the Ollama client; `chat` also records the call's timings when a collect() block is open."""

    def __init__(self, client):
        self._client = client

    def chat(self, **kw):
        res = self._client.chat(**kw)
        has_images = any((m.get("images") if isinstance(m, dict) else getattr(m, "images", None))
                         for m in kw.get("messages") or [])
        record(res, has_images)
        return res

    def __getattr__(self, name):
        return getattr(self._client, name)


def _rate(tokens: int, seconds: float) -> str:
    return f"{tokens / seconds:.1f} tok/s" if seconds > 0 else "n/a"


def describe(calls: list[dict]) -> list[str]:
    """One line per call. The prompt count can leave out a prefix Ollama had cached."""
    return [f"call {i}{' (image)' if c['images'] else ''}: prompt {c['prompt_tokens']} tok in {c['prompt_s']:.0f}s "
            f"({_rate(c['prompt_tokens'], c['prompt_s'])}) | generation {c['gen_tokens']} tok in {c['gen_s']:.0f}s "
            f"({_rate(c['gen_tokens'], c['gen_s'])}) | load {c['load_s']:.0f}s" for i, c in enumerate(calls, 1)]


def totals(calls: list[dict]) -> str:
    if not calls:
        return ""
    s = lambda k: sum(c[k] for c in calls)
    return (f"prompt {s('prompt_tokens')} tok en {s('prompt_s'):.0f} s · génération {s('gen_tokens')} tok en "
            f"{s('gen_s'):.0f} s · chargement {s('load_s'):.0f} s")
