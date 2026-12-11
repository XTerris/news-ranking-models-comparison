import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mind_pilot.budgets import budget_manifests
from mind_pilot.data import Impression, sha256
from mind_pilot.metrics import KEYS, aligned_scores, load_prediction
from mind_pilot.post_pilot import run


PILOT_CONFIG = Path(__file__).resolve().parents[1] / "config/pilot.json"


def early_days():
    return [Impression(i, "U1", datetime(2019, 11, 12 if i <= 15 else 13, 12), (),
                       ("N1", "N2"), (1, 0)) for i in range(1, 41)]


def test_nested_budget_manifests():
    rows = early_days()
    manifests = list(budget_manifests(rows, [42, 43]))
    assert manifests == list(budget_manifests(reversed(rows), [42, 43]))
    assert len(manifests) == 5
    seeds = [42, 43]
    full = manifests[-1]
    assert full["repeat"] is None and full["sampling_seed"] is None
    assert full["budget_pct"] == 100
    assert full["impression_ids"] == list(range(1, 41))
    for i, seed in enumerate(seeds):
        small, medium = manifests[2 * i:2 * i + 2]
        assert set(small["impression_ids"]) < set(medium["impression_ids"]) < set(full["impression_ids"])
        for entry, pct, expected in ((small, 10, [2, 3]), (medium, 30, [5, 8])):
            assert (entry["repeat"], entry["sampling_seed"], entry["budget_pct"]) == (i + 1, seed, pct)
            ids = entry["impression_ids"]
            assert ids == sorted(set(ids))
            assert [sum(x <= 15 for x in ids), sum(x > 15 for x in ids)] == expected
            assert entry["selected_impressions"] == len(ids) == sum(expected)
            assert entry["actual_fraction"] == len(ids) / 40
            assert [day["selected_impressions"] for day in entry["by_day"].values()] == expected
    assert manifests[0]["impression_ids"] != manifests[2]["impression_ids"]
    assert manifests[1]["impression_ids"] != manifests[3]["impression_ids"]
    assert full == list(budget_manifests(rows, [9]))[-1]


def toy_inputs(tmp_path):
    raw = tmp_path / "train"
    raw.mkdir()
    (raw / "news.tsv").write_text("".join(
        f"{news}\t{category}\tsub\t{title}\t\t\t[]\t[]\n"
        for news, category, title in (("N1", "a", "A"), ("N2", "b", "Two words"), ("N3", "a", "Long story today"))
    ))
    sizes, behaviors = {}, []
    for row in reversed(early_days()):
        i = row.impression_id
        candidates = "N2-1 N1-0" if i % 2 else "N3-1 N1-0 N2-0"
        sizes[i] = len(candidates.split())
        behaviors.append(f"{i}\tU1\t11/{row.time.day}/2019 12:00:00 PM\tN1\t{candidates}\n")
    behaviors.extend((
        "41\tU1\t11/13/2019 12:00:00 PM\t\tN1-0 N2-0\n",  # Ineligible.
        "101\tU1\t11/14/2019 12:00:00 PM\tN1\tN2-1 N1-0\n",
        "102\tU1\t11/14/2019 12:00:00 PM\tN1\tN3-0 N1-1 N2-0\n",
        "103\tU2\t11/14/2019 12:00:00 PM\t\tN1-0 N3-1 N2-0\n",
    ))
    (raw / "behaviors.tsv").write_text("".join(behaviors))
    config = json.loads(PILOT_CONFIG.read_text())
    config["min_validation_impressions"] = 3
    config["common_params"].update(n_estimators=3, max_depth=2, n_jobs=1, random_state=7)
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    return raw, sizes, config_path


def test_unverified_source_and_seed_alias_are_rejected(tmp_path):
    raw, _, config_path = toy_inputs(tmp_path)
    config = json.loads(config_path.read_text())
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="official MIND-small train"):
        run(raw, output, config, [42])
    config["ranker_params"]["seed"] = 19
    with pytest.raises(ValueError, match="XGBoost alias seed"):
        run(raw, output, config, [42], allow_unverified=True)
    assert not output.exists()


def test_post_pilot_toy_run(tmp_path):
    raw, train_sizes, config = toy_inputs(tmp_path)
    output = tmp_path / "output"
    subprocess.run([sys.executable, "-m", "mind_pilot.post_pilot", "--raw", str(raw), "--output", str(output),
                    "--config", str(config), "--sampling-seeds", "42", "43", "--allow-unverified-input"], check=True)

    def read_json(path):
        return json.loads((output / path).read_text())

    source = read_json("source.json")
    assert source["input"] == "unverified local TSVs" and not source["verified_official_train"]
    assert source["file_sha256"] == {name: sha256(raw / name) for name in ("news.tsv", "behaviors.tsv")}
    audit = read_json("audit.json")
    assert audit["behaviors"]["excluded_rows"] == 1
    assert audit["eligible_early_pool"]["impressions"] == 40
    assert audit["eligible_early_pool"]["time_max"] < audit["validation"]["time_min"]
    summary = read_json("summary.json")
    validation = pd.read_csv(output / summary["validation"]["metadata"], sep="\t")
    assert (output / "validation_ids.txt").read_text() == "101\n102\n103\n"
    assert summary["validation"]["all_predictions_match_candidate_keys_and_labels"]
    expected_users = validation.drop_duplicates("impression_id").set_index("impression_id").user_id
    assert expected_users.to_dict() == {101: "U1", 102: "U1", 103: "U2"}
    assert len(summary["repeats"]) == 2
    assert len(summary["budgets"]) == 5
    assert summary["repeats"][0]["budgets"]["100"] == summary["repeats"][1]["budgets"]["100"]
    assert len(list(output.glob("*/*/*/predictions.npz"))) == 10
    per_cell = {}
    for key, cell in summary["budgets"].items():
        manifest = read_json(cell["manifest"])
        ids = manifest["impression_ids"]
        assert not set(ids) & set(expected_users.index)
        assert set(cell["results"]) == {"classifier", "ranker"}
        per_cell[key] = {}
        for model, result_path in cell["results"].items():
            result = read_json(result_path)
            assert result["model"] == model
            assert result["manifest_sha256"] == sha256(output / cell["manifest"])
            assert result["train_groups"] == len(ids)
            assert result["train_rows"] == sum(train_sizes[i] for i in ids)
            assert result["budget_pct"] == manifest["budget_pct"]
            assert result["repeat"] == manifest["repeat"]
            assert result["sampling_seed"] == manifest["sampling_seed"]
            assert result["model_seed"] == result["parameters"]["random_state"] == 7
            booster = read_json(Path(result_path).with_name("booster_config.json"))
            assert int(booster["learner"]["generic_param"]["seed"]) == result["model_seed"]
            assert not result["verified_official_train"]
            assert result["git_commit"] == read_json(result["environment"])["git_commit"]
            assert result["validation_matrix_sha256"] == sha256(output / "validation.npz")
            prediction = aligned_scores(validation, load_prediction(output / result["predictions"]))
            assert prediction[KEYS + ["label"]].equals(validation[KEYS + ["label"]])
            scores = pd.read_csv(output / result["per_impression"], sep="\t").set_index("impression_id")
            pd.testing.assert_series_equal(scores.user_id, expected_users)
            assert np.isfinite(scores.ndcg_at_5).all()
            assert scores.ndcg_at_5.mean() == pytest.approx(result["ndcg_at_5"])
            per_cell[key][model] = (result["ndcg_at_5"], scores.ndcg_at_5)

    for repeat in summary["repeats"]:
        small = per_cell[repeat["budgets"]["10"]]
        full = per_cell[repeat["budgets"]["100"]]
        full_rank, full_cls, small_rank, small_cls = [cell[model] for cell, model in (
            (full, "ranker"), (full, "classifier"), (small, "ranker"), (small, "classifier"),
        )]
        paired = (full_rank[1] - full_cls[1]) - (small_rank[1] - small_cls[1])
        assert len(paired) == 3 and np.isfinite(paired).all()
        assert paired.mean() == pytest.approx((full_rank[0] - full_cls[0]) - (small_rank[0] - small_cls[0]))
