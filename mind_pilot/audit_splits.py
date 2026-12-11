"""Structural checks only, with an independent manifest for synthetic inputs."""

import argparse
import csv
import json
from pathlib import Path

from .data import (
    TRAIN_TSV_SHA256,
    parse_impression,
    read_behaviors,
    read_news,
    sha256,
    write_json,
)


def verify(directory, role, expected):
    if expected["role"] != role or expected["origin"] != "synthetic":
        raise ValueError(f"{role}: unexpected role or origin")
    hashes = {name: sha256(directory / name) for name in TRAIN_TSV_SHA256}
    if hashes != expected["file_sha256"] or hashes == TRAIN_TSV_SHA256:
        raise ValueError(f"{role}: unexpected SHA-256")
    return hashes


def records(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.reader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)


def inspect_split(directory, role):
    news, news_stats = read_news(directory / "news.tsv")
    metadata = {fields[0]: fields[1:] for fields in records(directory / "news.tsv")}
    path = directory / "behaviors.tsv"
    # Check event identity even for groups excluded from model training.
    ids, events, users = {}, {}, set()
    for fields in records(path):
        row = parse_impression(fields)
        event = row.user_id, row.time, row.history, tuple(sorted(row.candidates))
        labels = tuple(sorted(zip(row.candidates, row.labels)))
        if event in events:
            reason = "conflicting labels" if labels != events[event] else "same labels"
            raise ValueError(f"{role}: duplicate event ({reason})")
        if row.impression_id in ids:
            raise ValueError(f"{role}: duplicate local ID for different events")
        if len(set(row.candidates)) != len(row.candidates):
            raise ValueError(f"{role}: duplicate candidate")
        ids[row.impression_id] = event
        events[event] = labels
        users.add(row.user_id)
    if not events:
        raise ValueError(f"{role}: empty split")
    eligible, stats, _ = read_behaviors(path, news)
    if not eligible:
        raise ValueError(f"{role}: no eligible groups")
    if any(stats[f"{part}_news_coverage"]["missing_references"] for part in ("candidate", "history")):
        raise ValueError(f"{role}: missing news coverage")
    return {"news": news_stats, "behaviors": stats, "users": len(users)}, metadata, ids, events, users


def audit(train, dev, manifest):
    if train.resolve() == dev.resolve():
        raise ValueError("Expected separate directories")
    train_hashes = verify(train, "train", manifest["train"])
    dev_hashes = verify(dev, "dev", manifest["dev"])
    if train_hashes == dev_hashes:
        raise ValueError("Identical split hashes")
    first, news_a, ids_a, events_a, users_a = inspect_split(train, "train")
    second, news_b, ids_b, events_b, users_b = inspect_split(dev, "dev")
    common_news = news_a.keys() & news_b.keys()
    conflicts = sum(news_a[k] != news_b[k] for k in common_news)
    same_ids = ids_a.keys() & ids_b.keys()
    same_events = events_a.keys() & events_b.keys()
    overlap = {
        "shared_users": len(users_a & users_b),
        "shared_news": len(common_news),
        "metadata_conflicts": conflicts,
        "shared_local_ids": len(same_ids),
        "local_ids_different_events": sum(ids_a[k] != ids_b[k] for k in same_ids),
        "duplicate_events": len(same_events),
        "conflicting_labels": sum(events_a[k] != events_b[k] for k in same_events),
    }
    chronological = first["behaviors"]["time_max"] < second["behaviors"]["time_min"]
    if conflicts or same_events or same_ids or not chronological:
        raise ValueError(f"Stop for review: strict_chronology={chronological}, {overlap}")
    return {
        "origin": "synthetic",
        "train": first | {"file_sha256": train_hashes},
        "dev": second | {"file_sha256": dev_hashes},
        "overlap": overlap,
        "strict_chronology": chronological,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "dev", "manifest", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    try:
        report = audit(args.train, args.dev, json.loads(args.manifest.read_text()))
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "audit.json", report)


if __name__ == "__main__":
    main()
