"""Prepare only a bounded internal smoke test from verified train TSVs."""

import argparse
import json
import shutil
from itertools import groupby
from pathlib import Path

from .data import read_behaviors, read_news, slice_stats, temporal_split, write_json
from .post_pilot import input_provenance


def prepare(raw, output):
    source = input_provenance(raw)
    config = json.loads(Path("config/pilot.json").read_text())
    config["common_params"]["n_estimators"] = 4
    config["min_validation_impressions"] = 500
    news, _ = read_news(raw / "news.tsv")
    rows, _, _ = read_behaviors(raw / "behaviors.tsv", news)
    rows.sort(key=lambda row: (row.time, row.impression_id))
    early, late, boundary = temporal_split(rows, config)
    daily = {day.isoformat(): list(group)[:200] for day, group in groupby(early, lambda r: r.time.date())}
    selected = [row for group in daily.values() for row in group]
    validation = late[:500]
    ids = {row.impression_id for row in selected + validation}
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(raw / "news.tsv", output / "news.tsv")
    with (raw / "behaviors.tsv").open("rb") as src, (output / "behaviors.tsv").open("wb") as dst:
        for line in src:
            if int(line.split(b"\t", 1)[0]) in ids:
                dst.write(line)
    write_json(output / "config.json", config)
    write_json(
        output / "slice.json",
        {
            "purpose": "internal_smoke",
            "parent": source,
            "slice": input_provenance(output, allow_unverified=True),
            "validation_start": boundary.isoformat(),
            "early": slice_stats(selected),
            "late": slice_stats(validation),
            "early_by_day": {day: len(group) for day, group in daily.items()},
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.raw, args.output)


if __name__ == "__main__":
    main()
