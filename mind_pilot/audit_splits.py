"""Structural checks only for synthetic or independently referenced MIND-small splits."""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import urlsplit
from zipfile import BadZipFile, ZipFile

from .data import (
    SOURCE_URL,
    TRAIN_TSV_SHA256,
    parse_impression,
    read_behaviors,
    read_news,
    sha256,
    write_json,
)

# Pin only after an independent provenance review, never from the input under audit.
DEV_MANIFEST_SHA256: str | None = None


def verify_files(directory, role, expected):
    hashes = {name: sha256(directory / name) for name in TRAIN_TSV_SHA256}
    if hashes != expected:
        raise ValueError(f"{role}: unexpected TSV SHA-256")
    return hashes


def verify(directory, role, expected):
    if expected["role"] != role or expected["origin"] != "synthetic":
        raise ValueError(f"{role}: unexpected role or origin")
    hashes = verify_files(directory, role, expected["file_sha256"])
    if hashes == TRAIN_TSV_SHA256:
        raise ValueError(f"{role}: unexpected SHA-256")
    return hashes


def dev_reference(path):
    if not DEV_MANIFEST_SHA256:
        raise ValueError("No approved dev manifest SHA-256")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DEV_MANIFEST_SHA256:
        raise ValueError("Unapproved dev manifest SHA-256")
    ref = json.loads(raw)
    if not isinstance(ref, dict) or ref.get("role") != "dev" or ref.get("origin") != "MIND-small":
        raise ValueError("dev: unexpected role or origin")
    if not isinstance(ref.get("source_url"), str):
        raise TypeError("dev: missing source URL")
    source = urlsplit(ref["source_url"])
    version = ref.get("version")
    if source.scheme != "https" or not source.hostname or not isinstance(version, str) or not version.strip():
        raise ValueError("dev: missing source URL or version")
    files = ref.get("file_sha256")
    if not isinstance(files, dict) or files.keys() != TRAIN_TSV_SHA256.keys():
        raise ValueError("dev: missing TSV reference")
    for digest in [ref.get("archive_sha256"), *files.values()]:
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("dev: invalid SHA-256 reference")
    return ref


def verify_archive(path, ref):
    if sha256(path) != ref["archive_sha256"]:
        raise ValueError("dev: unexpected archive SHA-256")
    with ZipFile(path) as archive:
        for name, digest in ref["file_sha256"].items():
            if archive.namelist().count(name) != 1:
                raise ValueError(f"dev: expected one archive member {name}")
            with archive.open(name) as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    raise ValueError(f"dev: archive member SHA-256 mismatch for {name}")


def records(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.reader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)


def inspect_split(directory, role):
    path = directory / "news.tsv"
    try:
        news, news_stats = read_news(path)
        metadata = {fields[0]: fields[1:] for fields in records(path)}
        path = directory / "behaviors.tsv"
        stats, ids, events, users = inspect_behaviors(path, role, news)
    except csv.Error:
        raise ValueError(f"{role}: cannot parse {path.name}") from None
    return {"news": news_stats, "behaviors": stats, "users": len(users)}, metadata, ids, events, users


def inspect_behaviors(path, role, news):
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
    return stats, ids, events, users


def audit(train, dev, manifest=None, *, dev_manifest=None):
    if train.resolve() == dev.resolve():
        raise ValueError("Expected separate directories")
    if (manifest is None) == (dev_manifest is None):
        raise ValueError("Choose exactly one input mode")
    if dev_manifest is None:
        train_hashes = verify(train, "train", manifest["train"])
        dev_hashes = verify(dev, "dev", manifest["dev"])
        provenance = {"origin": "synthetic"}
    else:
        ref = dev_reference(dev_manifest)
        train_hashes = verify_files(train, "train", TRAIN_TSV_SHA256)
        archive = dev / "MINDsmall_dev.zip"
        verify_archive(archive, ref)
        dev_hashes = verify_files(dev, "dev", ref["file_sha256"])
        provenance = {
            "origin": "MIND-small",
            "train_source_url": SOURCE_URL,
            "dev_manifest_sha256": DEV_MANIFEST_SHA256,
            "dev_source_url": ref["source_url"],
            "dev_version": ref["version"],
            "dev_archive_sha256": ref["archive_sha256"],
            "dev_archive_bytes": archive.stat().st_size,
        }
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
        **provenance,
        "train": first | {"file_sha256": train_hashes},
        "dev": second | {"file_sha256": dev_hashes},
        "overlap": overlap,
        "strict_chronology": chronological,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "dev", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--manifest", type=Path, help="Synthetic train/dev manifest")
    mode.add_argument(
        "--official-dev-manifest", type=Path, help="Approved MIND-small dev manifest; train is pinned in data.py"
    )
    args = parser.parse_args()
    try:
        if args.official_dev_manifest:
            report = audit(args.train, args.dev, dev_manifest=args.official_dev_manifest)
        else:
            report = audit(args.train, args.dev, json.loads(args.manifest.read_text()))
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(args.output / "audit.json", report)
    except FileExistsError:
        parser.error("Output path already exists; choose a new directory")
    except BadZipFile:
        parser.error("dev: invalid archive")
    except (TypeError, KeyError):
        parser.error("Invalid manifest structure")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
