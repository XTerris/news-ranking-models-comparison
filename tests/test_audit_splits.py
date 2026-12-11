import csv
import json
import subprocess
import sys
from zipfile import ZipFile

import pytest

from mind_pilot import audit_splits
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


def official_fixture(tmp_path, monkeypatch, *, dev_rows=DEV):
    train, dev, synthetic = inputs(tmp_path, dev=dev_rows)
    monkeypatch.setattr(audit_splits, "TRAIN_TSV_SHA256", synthetic["train"]["file_sha256"])
    archive = dev / "MINDsmall_dev.zip"
    with ZipFile(archive, "w") as z:
        for name in ("news.tsv", "behaviors.tsv"):
            z.write(dev / name, name)
    path = tmp_path / "dev-reference.json"
    write_json(
        path,
        {
            "role": "dev",
            "origin": "MIND-small",
            "source_url": "https://example.org/toy.zip",
            "version": "fixture-1",
            "archive_sha256": sha256(archive),
            "file_sha256": synthetic["dev"]["file_sha256"],
        },
    )
    monkeypatch.setattr(audit_splits, "DEV_MANIFEST_SHA256", sha256(path))
    return train, dev, path


def official_cli(monkeypatch, train, dev, path, output):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "audit",
            "--train",
            str(train),
            "--dev",
            str(dev),
            "--official-dev-manifest",
            str(path),
            "--output",
            str(output),
        ],
    )
    main()


def test_official_mode_with_toy_references(tmp_path, monkeypatch):
    train, dev, path = official_fixture(tmp_path, monkeypatch)
    output = tmp_path / "output"
    official_cli(monkeypatch, train, dev, path, output)
    report = json.loads((output / "audit.json").read_text())
    assert report["origin"] == "MIND-small"
    assert report["dev_manifest_sha256"] == sha256(path)
    assert report["dev_archive_sha256"] == sha256(dev / "MINDsmall_dev.zip")
    assert report["dev_version"] == "fixture-1"
    assert report["strict_chronology"] is True
    assert report["train"]["file_sha256"] == audit_splits.TRAIN_TSV_SHA256
    assert report["dev"]["file_sha256"] == json.loads(path.read_text())["file_sha256"]


def test_no_reference_stops_before_reading_any_input(tmp_path, monkeypatch):
    monkeypatch.setattr(audit_splits, "DEV_MANIFEST_SHA256", None)
    with pytest.raises(ValueError, match="No approved dev manifest"):
        audit(tmp_path / "train", tmp_path / "dev", dev_manifest=tmp_path / "absent.json")


def test_wrong_directories(tmp_path, monkeypatch):
    train, dev, path = official_fixture(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="separate directories"):
        audit(train, train, dev_manifest=path)
    with pytest.raises(ValueError, match="train: unexpected TSV"):
        audit(dev, train, dev_manifest=path)


@pytest.mark.parametrize(
    "name",
    [
        "train/news.tsv",
        "train/behaviors.tsv",
        "dev/news.tsv",
        "dev/behaviors.tsv",
        "dev/MINDsmall_dev.zip",
        "dev-reference.json",
    ],
)
def test_wrong_bytes(tmp_path, monkeypatch, name):
    train, dev, path = official_fixture(tmp_path, monkeypatch)
    with (tmp_path / name).open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match="SHA-256"):
        audit(train, dev, dev_manifest=path)


@pytest.mark.parametrize(
    "field,value,reason",
    [
        ("role", "train", "role or origin"),
        ("origin", "synthetic", "role or origin"),
        ("source_url", "", "URL"),
        ("version", "", "version"),
        ("archive_sha256", None, "SHA-256"),
        ("file_sha256", {}, "TSV reference"),
    ],
)
def test_invalid_reference(tmp_path, monkeypatch, field, value, reason):
    train, dev, path = official_fixture(tmp_path, monkeypatch)
    write_json(path, json.loads(path.read_text()) | {field: value})
    monkeypatch.setattr(audit_splits, "DEV_MANIFEST_SHA256", sha256(path))
    with pytest.raises(ValueError, match=reason):
        audit(train, dev, dev_manifest=path)


def test_archive_must_contain_referenced_tsv(tmp_path, monkeypatch):
    train, dev, path = official_fixture(tmp_path, monkeypatch)
    archive = dev / "MINDsmall_dev.zip"
    with ZipFile(archive, "w") as z:
        z.writestr("news.tsv", NEWS)
        z.writestr("behaviors.tsv", TRAIN)
    write_json(path, json.loads(path.read_text()) | {"archive_sha256": sha256(archive)})
    monkeypatch.setattr(audit_splits, "DEV_MANIFEST_SHA256", sha256(path))
    with pytest.raises(ValueError, match="archive member SHA-256 mismatch"):
        audit(train, dev, dev_manifest=path)


@pytest.mark.parametrize(
    "rows,reason",
    [
        (DEV.replace("2\tU", "1\tU"), "local_ids_different_events': 1"),
        (DEV.replace("11/12", "11/11").replace("N1-1 N2-0", "N2-0 N1-1"), "duplicate_events': 1"),
        (DEV.replace("11/12", "11/11").replace("N1-1 N2-0", "N2-1 N1-0"), "conflicting_labels': 1"),
        (DEV.replace("11/12", "11/11").replace("U101", "U102"), "strict_chronology=False"),
        (DEV.replace("N1-1", "N1"), "invalid_candidate_or_label"),
    ],
)
def test_cli_stops_without_rows_or_report(tmp_path, monkeypatch, capsys, rows, reason):
    train, dev, path = official_fixture(tmp_path, monkeypatch, dev_rows=rows)
    output = tmp_path / "output"
    with pytest.raises(SystemExit) as exc:
        official_cli(monkeypatch, train, dev, path, output)
    assert exc.value.code != 0
    captured = capsys.readouterr()
    assert reason in captured.err
    assert not captured.out and "U101" not in captured.err and "U102" not in captured.err
    assert "N1-1" not in captured.err and "Traceback" not in captured.err
    assert not output.exists()


def test_synthetic_mode_rejects_reference_train(tmp_path, monkeypatch):
    train, dev, manifest = inputs(tmp_path)
    monkeypatch.setattr(audit_splits, "TRAIN_TSV_SHA256", manifest["train"]["file_sha256"])
    with pytest.raises(ValueError, match="train: unexpected SHA-256"):
        audit(train, dev, manifest)


def run_synthetic_cli(train, dev, manifest, output):
    path = output.parent / "manifest.json"
    write_json(path, manifest)
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "mind_pilot.audit_splits",
            "--train",
            train,
            "--dev",
            dev,
            "--manifest",
            path,
            "--output",
            output,
        ],
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("role,filename", [("train", "behaviors.tsv"), ("dev", "news.tsv")])
def test_oversized_tsv_field(tmp_path, role, filename):
    marker = "PRIVATE_FIELD"
    field = marker + "x" * csv.field_size_limit()
    train, dev, manifest = inputs(
        tmp_path,
        train=TRAIN.replace("N1-1", field) if role == "train" else TRAIN,
        dev_news=NEWS.replace("One", field) if role == "dev" else NEWS,
    )
    output = tmp_path / "output"
    result = run_synthetic_cli(train, dev, manifest, output)
    assert result.returncode != 0
    assert "Traceback" not in result.stderr and marker not in result.stderr
    assert not result.stdout and "U101" not in result.stderr
    assert f"{role}: cannot parse {filename}" in result.stderr
    assert not output.exists()


def test_existing_output_is_preserved(tmp_path):
    output = tmp_path / "output"
    output.mkdir()
    previous = output / "audit.json"
    previous.write_text("previous report")
    result = run_synthetic_cli(*inputs(tmp_path), output)
    assert result.returncode != 0
    assert "Traceback" not in result.stderr and "already exists" in result.stderr
    assert not result.stdout and "previous report" not in result.stderr
    assert list(output.iterdir()) == [previous]
    assert previous.read_text() == "previous report"
