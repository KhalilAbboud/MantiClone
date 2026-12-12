"""One lazy, serialized embedding model per process; no connection or user data cached."""
from threading import Lock


class LazyEmbedder:
    def __init__(self, factory):
        self._factory = factory
        self._model = None
        self._lock = Lock()

    def _get(self):
        if self._model is None:
            # Assign only after successful construction so a failed load is retryable.
            self._model = self._factory()
        return self._model

    def warmup(self):
        """Explicitly initialize for evaluation; ordinary requests stay lazy."""
        with self._lock:
            self._get()

    def __call__(self, texts):
        if len(texts) == 0:
            return []
        with self._lock:
            return self._get().encode(texts, normalize_embeddings=True, batch_size=8,
                                      show_progress_bar=False)
