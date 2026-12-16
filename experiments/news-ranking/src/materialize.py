"""Prepare the review engine inside a private directory."""

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[2] / "results/news-ranking"


def find_pair(data):
    path = data / "mind/train/behaviors.tsv"
    expected = json.loads((HERE.parent / "config.json").read_text())["protocol"]["mind"]
    with path.open("rb") as stream:
        if (
            hashlib.file_digest(stream, "sha256").hexdigest()
            != expected["train/behaviors.tsv"]
        ):
            raise ValueError("Unexpected MIND train file")
    seen = {}
    pairs = []
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            q, user, timestamp, history, candidates = line.rstrip("\r\n").split("\t")
            signature = user, timestamp, history, tuple(sorted(candidates.split()))
            if signature in seen:
                pairs.append(sorted((seen[signature], int(q))))
            seen[signature] = int(q)
    if len(pairs) != 1:
        raise ValueError("Expected exactly one reordered pair")
    return pairs[0]


def render(output, data=None, original=None):
    keep, drop = find_pair(data) if data else (501, 502)
    source = (HERE / "v3.py.in").read_bytes()
    source = source.replace(b"KEEP_EVENT", str(keep).encode()).replace(
        b"DROP_EVENT", str(drop).encode()
    )
    if data:
        refs = json.loads((RESULTS / "provenance.json").read_text())
        if hashlib.sha256(source).hexdigest() != refs["public_engine_sha256"]:
            raise ValueError("Public engine hash mismatch")
        if original is not None:
            source = original.read_bytes()
            expected = refs["original_files_sha256"]["v3.py"]
            if hashlib.sha256(source).hexdigest() != expected:
                raise ValueError("Historical engine hash mismatch")
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    target = output / "v3.py"
    if target.exists() and target.read_bytes() == source:
        return
    with target.open("xb") as stream:
        stream.write(source)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--original", type=Path)
    args = parser.parse_args()
    render(args.output, args.data, args.original)
