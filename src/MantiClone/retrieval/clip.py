"""CLIP: pictures and sentences in one 512-dimensional space, for image search next to the text indexes.
Images: clip-ViT-B-32. Questions: the multilingual (French) text encoder trained to land in that same space.
Both download from Hugging Face the first time and run on CPU."""
import hashlib
import io
import re

IMAGE_MODEL = "clip-ViT-B-32"
TEXT_MODEL = "sentence-transformers/clip-ViT-B-32-multilingual-v1"
DIM = 512


def image_key(data: bytes, engine: str = IMAGE_MODEL) -> str:
    """Cache identity shared by index writer and photo search."""
    return f"{hashlib.sha256(data).hexdigest()[:16]}.{re.sub(r'\W+', '_', engine)}"


def image_encoder():
    """bytes of PNG/JPEG images -> array (n, 512), L2-normalised."""
    from PIL import Image
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(IMAGE_MODEL)

    def encode(images: list[bytes]):
        pictures = [Image.open(io.BytesIO(b)).convert("RGB") for b in images]
        return model.encode(pictures, normalize_embeddings=True, convert_to_numpy=True)

    return encode


def text_encoder():
    """list of questions -> array (n, 512), L2-normalised."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(TEXT_MODEL)
    return lambda texts: model.encode(list(texts), normalize_embeddings=True, convert_to_numpy=True)
