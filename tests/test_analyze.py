import json
import shutil

import numpy as np
import pandas as pd
import pytest

from mind_pilot import post_pilot
from mind_pilot.analyze import analyze, resampled_means, summarize
from mind_pilot.data import write_json
from mind_pilot.metrics import load_prediction, ndcg_at_5


def test_user_draws_weight_impressions():
    draws = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    actual = resampled_means(np.array([0.1 + 0.3, -0.1]), np.array([2, 1]), draws)
    np.testing.assert_allclose(actual, [0.2, 0.1, 0.1, -0.1], atol=1e-15, rtol=0)


@pytest.mark.parametrize("scale", [-1, 0, 1])
def test_contrasts(scale):
    def pair(gap):
        return {"classifier": np.full(3, 0.8), "ranker": 0.8 + np.broadcast_to(gap, 3)}

    pairs = {(None, 100): pair(-0.2)}
    for seed, offset in [(43, 0.05), (42, -0.05)]:
        pairs[seed, 10] = pair(-0.2 - scale * np.array([0.1, 0.3, -0.1]) + offset)
        pairs[seed, 30] = pair(0)
    report = summarize(pairs, ["A", "A", "B"])
    assert report["C"] == pytest.approx(scale * 0.1)
    assert report["C_by_seed"] == pytest.approx({42: scale * 0.1 + 0.05, 43: scale * 0.1 - 0.05})
    if scale == 1:
        assert all(cell["delta"] < 0 for cell in report["cells"] if cell["budget_pct"] != 30)
        assert report["conditional_ci95"] == pytest.approx([-0.1, 0.2])


@pytest.fixture(scope="module")
def saved(tmp_path_factory, synthetic_data, config):
    raw = tmp_path_factory.mktemp("synthetic")
    synthetic_data(raw)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(post_pilot, "environment", lambda module: {"git_commit": "synthetic"})
        post_pilot.run(raw, raw / "run", config, [43, 42], allow_unverified=True)
    return raw / "run"


@pytest.fixture
def run(saved, tmp_path):
    return shutil.copytree(saved, tmp_path / "run")


def table_path(root):
    return root / "shared/budget_100pct/classifier/ndcg_per_impression.tsv.gz"


def test_runner_order_and_reproducibility(run):
    report = analyze(run)
    assert report["runner_schema_version"] == 2
    assert report["predictions_sha256_verified"] is True
    assert report["objectives"] == {"classifier": "binary:logistic", "ranker": "rank:ndcg"}
    assert not report["source"]["verified_official_train"]
    assert (report["impressions"], report["users"], report["repeated_users"]) == (3, 2, 1)
    assert len(report["cells"]) == 5
    assert list(report["C_by_seed"]) == [42, 43]
    path = table_path(run)
    pd.read_csv(path, sep="\t").iloc[::-1].to_csv(path, sep="\t", index=False)
    assert analyze(run) == report


@pytest.mark.parametrize(
    "fault, message",
    [
        ("missing", "impression IDs"),
        ("duplicate", "impression IDs"),
        ("user", "user mismatch"),
        ("inf", "invalid NDCG"),
        ("negative", "invalid NDCG"),
        ("large", "invalid NDCG"),
        ("mean", "mean mismatch"),
        ("swap", "prediction mismatch"),
    ],
)
def test_damaged_table(run, fault, message):
    path = table_path(run)
    table = pd.read_csv(path, sep="\t")
    if fault == "missing":
        table = table.iloc[1:]
    elif fault == "duplicate":
        table = pd.concat([table, table.iloc[:1]])
    elif fault == "user":
        table.loc[0, "user_id"] = "U123"
    elif fault == "swap":
        scores = table.ndcg_at_5
        table.loc[[scores.idxmin(), scores.idxmax()], "ndcg_at_5"] = [scores.max(), scores.min()]
    else:
        table.loc[0, "ndcg_at_5"] = {"inf": np.inf, "negative": -1, "large": 2, "mean": 0}[fault]
    table.to_csv(path, sep="\t", index=False)
    with pytest.raises(ValueError, match=message):
        analyze(run)


@pytest.mark.parametrize("name", ["validation.npz", "validation_ids.txt", "shared/budget_100pct/manifest.json"])
def test_hashes(run, name):
    with (run / name).open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match="SHA-256"):
        analyze(run)


@pytest.mark.parametrize(
    "field,value",
    [
        ("model", "ranker"),
        ("model_seed", 42),
        ("sampling_seed", 42),
        ("budget_pct", 30),
        ("validation_matrix_sha256", ""),
        ("manifest_sha256", ""),
        ("per_impression", "wrong.tsv.gz"),
    ],
)
def test_wrong_result(run, field, value):
    path = table_path(run).with_name("result.json")
    write_json(path, json.loads(path.read_text()) | {field: value})
    with pytest.raises(ValueError, match=field):
        analyze(run)


@pytest.mark.parametrize("fault", ["extra full", "missing pair", "second full"])
def test_incomplete_design(run, fault):
    path = run / "summary.json"
    summary = json.loads(path.read_text())
    if fault == "extra full":
        summary["budgets"]["another"] = summary["budgets"]["shared/budget_100pct"]
    elif fault == "second full":
        summary["repeats"][1]["budgets"]["100"] = "another"
    else:
        del summary["budgets"]["repeat_1/budget_10pct"]["results"]["classifier"]
    write_json(path, summary)
    with pytest.raises(ValueError, match="budget|pair|shared"):
        analyze(run)


def test_false_official_claim(run):
    path = run / "source.json"
    write_json(path, json.loads(path.read_text()) | {"verified_official_train": True})
    with pytest.raises(ValueError, match="verified_official_train"):
        analyze(run)


def test_inconsistent_metadata_users(run):
    path = run / "validation_metadata.tsv.gz"
    frame = pd.read_csv(path, sep="\t")
    frame.loc[0, "user_id"] = "U123"
    frame.to_csv(path, sep="\t", index=False)
    with pytest.raises(ValueError, match="users"):
        analyze(run)


def test_changed_scores_preserve_ranking_and_ndcg(run):
    path = table_path(run).with_name("predictions.npz")
    before = load_prediction(path)
    with np.load(path) as arrays:
        changed = dict(arrays)
    changed["score"] = changed["score"] * 0.5
    np.savez(path, **changed)
    after = load_prediction(path)
    assert not before.score.equals(after.score)
    assert before.drop(columns="score").equals(after.drop(columns="score"))
    assert before.score.rank().equals(after.score.rank())
    assert ndcg_at_5(before)[1].equals(ndcg_at_5(after)[1])
    with pytest.raises(ValueError, match=r"predictions\.npz.*SHA-256"):
        analyze(run)


@pytest.mark.parametrize("model,objective", [("ranker", "rank:pairwise"), ("classifier", "binary:hinge")])
def test_consistent_but_wrong_objective(run, model, objective):
    config_path = run / "config.json"
    config = json.loads(config_path.read_text())
    config[f"{model}_params"]["objective"] = objective
    write_json(config_path, config)
    summary = json.loads((run / "summary.json").read_text())
    for cell in summary["budgets"].values():
        path = run / cell["results"][model]
        result = json.loads(path.read_text())
        result["parameters"]["objective"] = objective
        write_json(path, result)
    with pytest.raises(ValueError, match=f"{model}.*objective"):
        analyze(run)


def test_legacy_requires_opt_in_and_does_not_backfill_hashes(run):
    path = run / "summary.json"
    summary = json.loads(path.read_text())
    summary["schema_version"] = 1
    write_json(path, summary)
    for cell in summary["budgets"].values():
        for link in cell["results"].values():
            result = json.loads((run / link).read_text())
            del result["predictions_sha256"]
            write_json(run / link, result)
    with pytest.raises(ValueError, match="--allow-legacy"):
        analyze(run)
    report = analyze(run, allow_legacy=True)
    assert report["runner_schema_version"] == 1
    assert report["predictions_sha256_verified"] is False
    assert "predictions_sha256" not in json.loads(table_path(run).with_name("result.json").read_text())


def test_legacy_flag_cannot_bypass_missing_hash_in_new_run(run):
    path = table_path(run).with_name("result.json")
    result = json.loads(path.read_text())
    del result["predictions_sha256"]
    write_json(path, result)
    with pytest.raises(ValueError, match=r"predictions\.npz.*SHA-256"):
        analyze(run, allow_legacy=True)
