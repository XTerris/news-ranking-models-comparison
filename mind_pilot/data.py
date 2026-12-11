import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

SOURCE_PAGE = "https://msnews.github.io/"
FORMAT_PAGE = "https://learn.microsoft.com/en-us/azure/open-datasets/dataset-microsoft-news"
SOURCE_URL = "https://huggingface.co/datasets/Recommenders/MIND/resolve/2115068f457b577f93a268fffe22373e45727d89/MINDsmall_train.zip"
ARCHIVE_SHA256 = "6ef97a271580b98ccfc4301ada55cc639423cb0576a78b8dcfcf74a4dbcc3194"
TRAIN_TSV_SHA256 = {
    "behaviors.tsv": "a424547c8fa17c9ea4879c2110221c2b2f2709f4f7615ede0b0d8e4765158658",
    "news.tsv": "cd49d7da275e9c405f627d75a0de9d4ec6ad43ff8a8db5d23a447591676e09d6",
}
NEWS_FIELDS = ("news_id", "category", "subcategory", "title", "abstract", "url", "title_entities", "abstract_entities")
ID_RE = re.compile(r"N[0-9]+\Z")


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def obtain_data(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "MINDsmall_train.zip"
    if not archive.exists():
        temporary = archive.with_suffix(".part")
        with urlopen(SOURCE_URL, timeout=120) as response, temporary.open("wb") as target:
            while chunk := response.read(1024 * 1024):
                target.write(chunk)
        temporary.replace(archive)
    archive_hash = sha256(archive)
    if archive_hash != ARCHIVE_SHA256:
        raise ValueError(f"Unexpected archive SHA-256: {archive_hash}")
    with ZipFile(archive) as source:
        # Extract exactly these two train files, never dev or embeddings.
        for name in ("behaviors.tsv", "news.tsv"):
            with source.open(name) as stream, (root / name).open("wb") as target:
                while chunk := stream.read(1024 * 1024):
                    target.write(chunk)
    return {
        "dataset": "MIND-small official train only",
        "source_page": SOURCE_PAGE,
        "format_page": FORMAT_PAGE,
        "download_url": SOURCE_URL,
        "source_note": "MIND page mirror yjw1029/MIND returned HTTP 401; legacy Azure returned HTTP 409. Used the unmodified archive from the mirror referenced by recommenders-team/recommenders/datasets/mind.py.",
        "archive_sha256": archive_hash,
        "archive_bytes": archive.stat().st_size,
        "file_sha256": {name: sha256(root / name) for name in ("behaviors.tsv", "news.tsv")},
        "official_dev_used": False,
    }


@dataclass(frozen=True, slots=True)
class News:
    category: str
    title: str


@dataclass(frozen=True, slots=True)
class Impression:
    impression_id: int
    user_id: str
    time: datetime
    history: tuple[str, ...]
    candidates: tuple[str, ...]
    labels: tuple[int, ...]


def read_news(path):
    news, missing, duplicates, malformed = {}, Counter(), set(), 0
    total = 0
    with Path(path).open(encoding="utf-8", newline="") as stream:
        for fields in csv.reader(stream, delimiter="\t", quoting=csv.QUOTE_NONE):
            total += 1
            if len(fields) != 8 or not ID_RE.fullmatch(fields[0]):
                malformed += 1
                continue
            missing.update(name for name, value in zip(NEWS_FIELDS, fields) if not value)
            if fields[0] in news:
                duplicates.add(fields[0])
            news[fields[0]] = News(fields[1], fields[3])
    if malformed or duplicates:
        raise ValueError(f"Ambiguous news metadata: {malformed} malformed rows, {len(duplicates)} duplicate IDs")
    return news, {"rows": total, "unique_news_ids": len(news), "malformed_rows": malformed,
                  "duplicate_ids": len(duplicates), "missing_fields": dict(missing), "columns": list(NEWS_FIELDS)}


def parse_impression(fields):
    if len(fields) != 5:
        raise ValueError("wrong_column_count")
    raw_id, user, raw_time, history, candidates = fields
    if not re.fullmatch(r"[1-9][0-9]*", raw_id):
        raise ValueError("invalid_impression_id")
    if not re.fullmatch(r"U[0-9]+", user):
        raise ValueError("invalid_user_id")
    try:
        time = datetime.strptime(raw_time, "%m/%d/%Y %I:%M:%S %p")
    except ValueError:
        raise ValueError("invalid_time") from None
    history_ids = tuple(history.split())
    if any(not ID_RE.fullmatch(x) for x in history_ids):
        raise ValueError("invalid_history")
    ids, labels = [], []
    for candidate in candidates.split():
        news_id, separator, label = candidate.rpartition("-")
        if not separator or not ID_RE.fullmatch(news_id) or label not in ("0", "1"):
            raise ValueError("invalid_candidate_or_label")
        ids.append(news_id)
        labels.append(int(label))
    if not ids:
        raise ValueError("empty_candidate_list")
    return Impression(int(raw_id), user, time, history_ids, tuple(ids), tuple(labels))


def read_behaviors(path, news):
    parsed, excluded = [], []
    reasons, ids, missing_fields = Counter(), Counter(), Counter()
    candidates_seen, histories_seen, missing_candidates, missing_history = Counter(), Counter(), Counter(), Counter()
    total = empty_histories = duplicate_candidate_rows = 0
    with Path(path).open(encoding="utf-8", newline="") as stream:
        for line, fields in enumerate(csv.reader(stream, delimiter="\t", quoting=csv.QUOTE_NONE), 1):
            total += 1
            if fields and fields[0].isdigit():
                ids[int(fields[0])] += 1
            if len(fields) == 5:
                missing_fields.update(name for name, value in zip(("impression_id", "user_id", "time", "history", "candidates"), fields) if not value)
            try:
                row = parse_impression(fields)
            except ValueError as error:
                reason = str(error)
                reasons[reason] += 1
                excluded.append((line, fields[0] if fields else "", reason))
                continue
            empty_histories += not row.history
            candidates_seen.update(row.candidates)
            histories_seen.update(row.history)
            missing_candidates.update(x for x in row.candidates if x not in news)
            missing_history.update(x for x in row.history if x not in news)
            if len(set(row.candidates)) != len(row.candidates):
                duplicate_candidate_rows += 1
            parsed.append((line, row))
    eligible = []
    for line, row in parsed:
        row_reasons = []
        if ids[row.impression_id] != 1:
            row_reasons.append("duplicate_impression_id")
        if len(set(row.candidates)) != len(row.candidates):
            row_reasons.append("duplicate_candidate_in_impression")
        if 1 not in row.labels:
            row_reasons.append("no_click")
        if 0 not in row.labels:
            row_reasons.append("no_nonclick")
        if row_reasons:
            reasons.update(row_reasons)
            excluded.append((line, str(row.impression_id), ";".join(row_reasons)))
        else:
            eligible.append(row)

    def reference_stats(all_ids, unknown):
        return {"references": all_ids.total(), "missing_references": unknown.total(),
                "missing_reference_fraction": unknown.total() / max(1, all_ids.total()),
                "unique_ids": len(all_ids), "unique_missing_ids": len(unknown),
                "unique_missing_fraction": len(unknown) / max(1, len(all_ids))}

    parsed_rows = [row for _, row in parsed]
    audit = {"rows": total, "parseable_rows": len(parsed), "eligible_impressions": len(eligible),
             "excluded_rows": len(excluded), "exclusion_reason_counts": dict(reasons),
             "reason_counts_can_overlap": True, "missing_fields": dict(missing_fields),
             "empty_history_parseable_rows": empty_histories,
             "unique_impression_ids": len(ids), "duplicate_impression_ids": sum(n > 1 for n in ids.values()),
             "duplicate_candidate_rows": duplicate_candidate_rows,
             "time_min": min(r.time for r in parsed_rows).isoformat(),
             "time_max": max(r.time for r in parsed_rows).isoformat(),
             "candidate_news_coverage": reference_stats(candidates_seen, missing_candidates),
             "history_news_coverage": reference_stats(histories_seen, missing_history),
             "eligibility": "whole parseable impression, unique impression/candidate IDs, >=1 click and >=1 nonclick",
             "timezone": "unspecified in source; preserve source wall-clock times without conversion"}
    return eligible, audit, sorted(excluded)


def temporal_split(rows, config):
    boundary = datetime.fromisoformat(config["validation_start"])
    early = [r for r in rows if r.time < boundary]
    validation = [r for r in rows if r.time >= boundary]
    if not early or len(validation) < config["min_validation_impressions"]:
        raise ValueError("Insufficient temporal split")
    if any(r.time.date() != boundary.date() for r in validation):
        raise ValueError("Validation must be the final single calendar day")
    assert max(r.time for r in early) < min(r.time for r in validation)
    assert not {r.impression_id for r in early} & {r.impression_id for r in validation}
    return early, validation, boundary


def split_and_sample(rows, config):
    early, validation, boundary = temporal_split(rows, config)
    by_day = defaultdict(list)
    for row in early:
        by_day[row.time.date().isoformat()].append(row)
    rng = np.random.default_rng(config["seed"])
    selected, daily = [], {}
    for day, pool in sorted(by_day.items()):
        pool.sort(key=lambda r: r.impression_id)
        count = int(np.floor(len(pool) * config["budget_fraction"] + 0.5))
        indices = rng.choice(len(pool), size=count, replace=False)
        selected.extend(pool[int(i)] for i in indices)
        daily[day] = {"eligible_pool": len(pool), "selected": count, "fraction": count / len(pool)}
    selected.sort(key=lambda r: r.impression_id)
    validation.sort(key=lambda r: r.impression_id)
    return selected, validation, early, {
        "validation_start": boundary.isoformat(), "context_impressions": 0,
        "context_rule": "none needed: only immutable news attributes and the supplied pre-impression history",
        "rounding": "per day floor(0.1 * eligible_day_count + 0.5), half up; no replacement",
        "sampling": "numpy PCG64 seed 42, days ascending, numeric impression IDs ascending before choice",
        "by_day": daily, "actual_fraction": len(selected) / len(early),
        "strict_time_order": True, "disjoint_impression_ids": True,
    }


def slice_stats(rows):
    return {"impressions": len(rows), "users": len({r.user_id for r in rows}),
            "candidates": sum(len(r.candidates) for r in rows), "clicks": sum(sum(r.labels) for r in rows),
            "time_min": min(r.time for r in rows).isoformat(), "time_max": max(r.time for r in rows).isoformat()}
