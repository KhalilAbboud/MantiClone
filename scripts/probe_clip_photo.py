"""Local diagnostic: bypass near-duplicate lookup and show CLIP-only scores.
No cloud requests, ticket operations or index writes. For the local operator.
"""
import argparse
import json
from pathlib import Path

from MantiClone.ingest.load import connect
from MantiClone.retrieval.clip_photo import make_clip_photo_fn, MIN_COSINE, MIN_MARGIN
from MantiClone.retrieval.scope import PRIMARY, SECONDARY


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--manual", choices=[PRIMARY, SECONDARY], default=PRIMARY)
    args = parser.parse_args(argv)
    report = {}
    with connect() as conn:
        make_clip_photo_fn(conn)(args.image.read_bytes(), ["maintenance"],
                                 document_ids=[args.manual], diagnostics=report)
    print(json.dumps({"manual": args.manual, "min_cosine": MIN_COSINE,
                      "min_margin": MIN_MARGIN, **report}, indent=2))


if __name__ == "__main__":
    main()
