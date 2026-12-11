import json
from collections import Counter
from datetime import datetime
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mind_pilot import post_pilot
from mind_pilot.metrics import load_prediction, ndcg_at_5


def read_json(path):
    return json.loads(path.read_text())


@pytest.fixture
def config():
    params = read_json(Path(__file__).resolve().parents[1] / "config/pilot.json")
    params["common_params"].update(random_state=7, n_jobs=1, n_estimators=4)
    params.update(validation_start="2019-11-14T00:00:00", min_validation_impressions=3)
    return params


@pytest.fixture
def candidates(tmp_path):
    (tmp_path / "news.tsv").write_text("".join(
        f"N{i}\tc{i % 2}\tsub\t{'word ' * i}\tabstract\turl\t[]\t[]\n" for i in range(1, 8)
    ))
    lines, records = [], []
    for i, day in enumerate([12] * 15 + [13] * 25 + [14] * 3, 1):
        time = datetime(2019, 11, day, 0, i % 41)
        user = f"U{1 + i % 2}"
        size = 2 + i % 5
        labels = [(f"N{j + 1}", int(j == i % size)) for j in range(size)]
        items = " ".join(f"{news}-{y}" for news, y in labels)
        lines.append(f"{i}\t{user}\t{time:%m/%d/%Y %I:%M:%S %p}\tN7\t{items}\n")
        records.extend((i, news, y, user, time) for news, y in labels)
    (tmp_path / "behaviors.tsv").write_text("".join(lines))
    return pd.DataFrame(records, columns=["qid", "news_id", "y", "user_id", "time"])


@pytest.mark.parametrize("seeds", [[], [42, 42], [42, -1]])
def test_invalid_seeds(tmp_path, config, seeds):
    with pytest.raises(ValueError, match="distinct nonnegative"):
        post_pilot.run(tmp_path, tmp_path / "out", config, seeds)


@pytest.mark.parametrize("filename", ["news.tsv", "behaviors.tsv"])
def test_verify_both_inputs(tmp_path, config, candidates, monkeypatch, filename):
    output = tmp_path / "out"
    monkeypatch.setattr(post_pilot, "fit_pair", lambda *args: pytest.fail("Unexpected training"))
    with pytest.raises(ValueError, match="SHA-256"):
        post_pilot.run(tmp_path, output, config, [42])
    assert not output.exists()
    hashes = {p.name: sha256(p.read_bytes()).hexdigest() for p in tmp_path.glob("*.tsv")}
    monkeypatch.setattr(post_pilot, "TRAIN_TSV_SHA256", hashes)
    assert post_pilot.input_provenance(tmp_path)["verified_official_train"] is True
    with (tmp_path / filename).open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="SHA-256"):
        post_pilot.run(tmp_path, output, config, [42])
    assert not output.exists()


def check_candidates(path, expected):
    with np.load(path) as arrays:
        actual = list(zip(arrays["qid"], arrays["news_id"], arrays["y"], strict=True))
        assert sorted(actual) == sorted(expected[["qid", "news_id", "y"]].itertuples(index=False, name=None))
        if "score" in arrays:
            assert len(arrays["score"]) == len(actual)
            assert np.isfinite(arrays["score"]).all()


def check_metrics(output, result, validation):
    prediction = output / result["predictions"]
    check_candidates(prediction, validation)
    _, recomputed = ndcg_at_5(load_prediction(prediction))
    table = pd.read_csv(output / result["per_impression"], sep="\t").set_index(
        "impression_id"
    ).sort_index()
    users = validation.set_index("qid").user_id.groupby(level=0).first()
    assert table.index.is_unique
    assert table.index.equals(users.index)
    assert not table.isna().any().any()
    assert table.user_id.equals(users)
    np.testing.assert_allclose(table.ndcg_at_5, recomputed.loc[table.index], atol=1e-12, rtol=0)
    assert table.ndcg_at_5.mean() == pytest.approx(result["ndcg_at_5"], abs=1e-12)
    return table.ndcg_at_5


def contrast(full, small):
    return (full - small).mean()


def test_contrast_direction():
    assert contrast(pd.Series([0.01]), pd.Series([0.03])) == pytest.approx(-0.02)


def test_paired_workers_and_saved_results(tmp_path, config, candidates, monkeypatch):
    output = tmp_path / "out"
    boundary = datetime.fromisoformat(config["validation_start"])
    early = candidates[candidates.time < boundary]
    validation = candidates[candidates.time >= boundary]
    assert early.time.max() < boundary == validation.time.min()
    assert validation.qid.nunique() == 3 and validation.user_id.nunique() == 2
    workers = Counter()
    training_files = {}
    original_run = post_pilot.subprocess.run
    original_fit = post_pilot.fit_pair

    def track_worker(cmd, *args, **kwargs):
        result = original_run(cmd, *args, **kwargs)
        if "mind_pilot.worker" in cmd:
            target = Path(cmd[cmd.index("--output") + 1]).parent
            assert Path(cmd[cmd.index("--train-file") + 1]) == training_files[target]
            workers[target, cmd[cmd.index("--model") + 1]] += 1
        return result

    def inspect_fit(root, target, train_file, *args):
        ids = read_json(target / "manifest.json")["impression_ids"]
        assert set(ids) <= set(early.qid)
        assert set(ids).isdisjoint(validation.qid)
        check_candidates(train_file, early[early.qid.isin(ids)])
        training_files[target] = train_file
        return original_fit(root, target, train_file, *args)

    # Keep host-specific sysctl and Git probes outside the synthetic run.
    monkeypatch.setattr(post_pilot, "environment", lambda module: {"git_commit": "synthetic"})
    monkeypatch.setattr(post_pilot.subprocess, "run", track_worker)
    monkeypatch.setattr(post_pilot, "fit_pair", inspect_fit)
    post_pilot.run(tmp_path, output, config, [42, 43], allow_unverified=True)
    assert read_json(output / "source.json")["verified_official_train"] is False
    summary = read_json(output / "summary.json")
    check_candidates(output / "validation.npz", validation)
    shared = "shared/budget_100pct"
    expected = {shared: (None, None, 100)}
    assert len(summary["repeats"]) == 2
    for i, seed in enumerate([42, 43], 1):
        budgets = {"100": shared}
        for pct in (10, 30):
            key = f"repeat_{i}/budget_{pct}pct"
            budgets[str(pct)] = key
            expected[key] = (i, seed, pct)
        assert summary["repeats"][i - 1] == dict(repeat=i, sampling_seed=seed, budgets=budgets)
    models = ("classifier", "ranker")
    assert workers == Counter((output / key, model) for key in expected for model in models)
    assert summary["budgets"].keys() == expected.keys()
    gaps, means = {}, {}
    for key, cell in summary["budgets"].items():
        manifest = output / cell["manifest"]
        assert manifest == output / key / "manifest.json"
        digest = sha256(manifest.read_bytes()).hexdigest()
        assert digest == cell["manifest_sha256"]
        data = read_json(manifest)
        for record in (data, cell):
            assert (record["repeat"], record["sampling_seed"], record["budget_pct"]) == expected[key]
        ids = data["impression_ids"]
        assert len(set(ids)) == len(ids) == {10: 5, 30: 13, 100: 40}[data["budget_pct"]]
        scores, metrics = {}, {}
        for model in models:
            path = output / cell["results"][model]
            assert path == output / key / model / "result.json"
            result = read_json(path)
            assert result["model"] == model
            assert result["parameters"]["objective"] == config[f"{model}_params"]["objective"]
            assert result["train_groups"] == len(ids)
            assert result["train_rows"] == early.qid.isin(ids).sum()
            assert result["validation_rows"] == len(validation)
            assert result["predictions"] == f"{key}/{model}/predictions.npz"
            assert result["per_impression"] == f"{key}/{model}/ndcg_per_impression.tsv.gz"
            assert result["manifest_sha256"] == digest
            assert result["model_seed"] == result["parameters"]["random_state"] == 7
            assert result["verified_official_train"] is False
            scores[model] = check_metrics(output, result, validation)
            metrics[model] = result["ndcg_at_5"]
        gaps[key] = scores["ranker"] - scores["classifier"]
        means[key] = metrics["ranker"] - metrics["classifier"]
        print(key, metrics, means[key])
    contrasts = []
    for repeat in summary["repeats"]:
        small = repeat["budgets"]["10"]
        value = contrast(gaps[shared], gaps[small])
        assert value == pytest.approx(means[shared] - means[small], abs=1e-12)
        contrasts.append(value)
        print("Contrast", repeat["sampling_seed"], value)
    small_means = [means[r["budgets"]["10"]] for r in summary["repeats"]]
    assert np.mean(contrasts) == pytest.approx(means[shared] - np.mean(small_means), abs=1e-12)
    print("Mean contrast", np.mean(contrasts))
