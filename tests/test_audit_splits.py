import json
import sys

import pytest

from mind_pilot.audit_splits import audit, main
from mind_pilot.data import sha256, write_json

NEWS = "N1\ta\tb\tOne\ttext\turl\t[]\t[]\nN2\ta\tb\tTwo\ttext\turl\t[]\t[]\n"
TRAIN = "1\tU101\t11/11/2019 1:00:00 PM\tN1\tN1-1 N2-0\n"
DEV = "2\tU101\t11/12/2019 1:00:00 PM\tN1\tN1-1 N2-0\n"


def inputs(tmp_path, train=TRAIN, dev=DEV, dev_news=NEWS):
    manifest = {}
    for role, lines, news in [("train", train, NEWS), ("dev", dev, dev_news)]:
        directory = tmp_path / role
        directory.mkdir()
        (directory / "news.tsv").write_text(news)
        (directory / "behaviors.tsv").write_text(lines)
        manifest[role] = {
            "role": role,
            "origin": "synthetic",
            "file_sha256": {p.name: sha256(p) for p in directory.iterdir()},
        }
    return tmp_path / "train", tmp_path / "dev", manifest


def test_aggregate_cli(tmp_path, monkeypatch):
    train, dev, manifest = inputs(
        tmp_path, train=TRAIN + TRAIN.replace("1\tU101", "3\tU102").replace("N1-1", "N1-0")
    )
    path = tmp_path / "manifest.json"
    write_json(path, manifest)
    output = tmp_path / "output"
    monkeypatch.setattr(
        sys,
        "argv",
        ["audit", "--train", str(train), "--dev", str(dev), "--manifest", str(path), "--output", str(output)],
    )
    main()
    text = (output / "audit.json").read_text()
    assert "U101" not in text
    report = json.loads(text)
    assert report["overlap"]["shared_users"] == 1 and report["overlap"]["shared_news"] == 2
    assert report["train"]["behaviors"]["exclusion_reason_counts"] == {"no_click": 1}
    assert report["train"]["behaviors"]["eligible_impressions"] == 1
    assert report["dev"]["behaviors"]["candidate_news_coverage"]["missing_references"] == 0


@pytest.mark.parametrize(
    "dev,reason",
    [
        (DEV.replace("2\tU", "1\tU"), "local_ids_different_events': 1"),
        (TRAIN.replace("N1-1 N2-0", "N2-0 N1-1"), "duplicate_events': 1"),
        (DEV.replace("11/12", "11/11").replace("N1-1 N2-0", "N2-1 N1-0"), "conflicting_labels': 1"),
        (DEV.replace("11/12", "11/10"), "strict_chronology=False"),
        (DEV.replace("N1-1", "N1"), "invalid_candidate_or_label"),
        (DEV.replace("N1-1", "N1-0"), "no eligible"),
        (DEV.replace("N1-1", "N3-1"), "missing news"),
        (DEV.replace("N1-1", "N2-1"), "duplicate candidate"),
        (DEV + DEV.replace("U101", "U102"), "duplicate local ID"),
        (DEV + DEV.replace("2\tU", "3\tU"), "duplicate event"),
        (TRAIN, "Identical split hashes"),
    ],
)
def test_reject_ambiguous_inputs(tmp_path, dev, reason):
    with pytest.raises(ValueError, match=reason):
        audit(*inputs(tmp_path, dev=dev))


def test_metadata_conflict_outside_features(tmp_path):
    with pytest.raises(ValueError, match="metadata_conflicts': 1"):
        audit(*inputs(tmp_path, dev_news=NEWS.replace("url", "other", 1)))


@pytest.mark.parametrize("field", ["role", "origin", "file_sha256"])
def test_bad_provenance(tmp_path, field):
    train, dev, manifest = inputs(tmp_path)
    manifest["dev"][field] = "wrong"
    with pytest.raises(ValueError, match="role or origin|SHA-256"):
        audit(train, dev, manifest)
