"""Validate and analyze a saved post_pilot run without fitting models."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .budgets import BUDGETS, ROUNDING
from .data import TRAIN_TSV_SHA256, sha256, write_json
from .features import FEATURES
from .metrics import aligned_scores, load_prediction, ndcg_at_5
from .post_pilot import MODELS, SCHEMA_VERSION

OBJECTIVES = {"classifier": "binary:logistic", "ranker": "rank:ndcg"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text())


def check_fields(record, expected, context):
    for key, value in expected.items():
        require(key in record and record[key] == value, f"{context}: inconsistent {key}")


def validation_data(root, info):
    ids_file = root / info["ids"]
    matrix = root / "validation.npz"
    require(sha256(ids_file) == info["validation_ids_sha256"], "Validation IDs SHA-256 mismatch")
    require(sha256(matrix) == info["validation_matrix_sha256"], "Validation matrix SHA-256 mismatch")
    ids = sorted(map(int, ids_file.read_text().splitlines()))
    require(len(set(ids)) == len(ids) == info["impressions"] > 0, "Invalid validation IDs")
    frame = pd.read_csv(root / info["metadata"], sep="\t").sort_values(["impression_id", "news_id"])
    require(
        pd.api.types.is_string_dtype(frame.user_id.dtype)
        and len(frame) == info["candidates"]
        and frame.user_id.str.fullmatch(r"U[0-9]+").all()
        and not frame.user_id.isna().any(),
        "Invalid validation metadata",
    )
    with np.load(matrix) as data:
        for column, key in [("impression_id", "qid"), ("news_id", "news_id"), ("label", "y")]:
            require(np.array_equal(frame[column], data[key]), f"Validation metadata mismatch: {column}")
    users = frame[["impression_id", "user_id"]].drop_duplicates().set_index("impression_id").user_id
    require(users.index.tolist() == ids, "Inconsistent validation IDs or users")
    return frame, users


def layout(summary, config):
    seeds = config["sampling_seeds"]
    require(
        seeds and all(type(s) is int and s >= 0 for s in seeds) and len(set(seeds)) == len(seeds),
        "Invalid sampling seeds",
    )
    repeats = summary["repeats"]
    require(len(repeats) == len(seeds), "Incomplete repeats")
    shared = repeats[0]["budgets"]["100"]
    expected = {shared: (None, None, 100)}
    for i, (seed, repeat) in enumerate(zip(seeds, repeats), 1):
        check_fields(repeat, {"repeat": i, "sampling_seed": seed}, "repeat")
        links = repeat["budgets"]
        require(set(links) == {"10", "30", "100"} and links["100"] == shared, "Expected one shared 100%")
        for pct in (10, 30):
            key = links[str(pct)]
            require(key not in expected, "Reused partial budget")
            expected[key] = (i, seed, pct)
    require(summary["budgets"].keys() == expected.keys(), "Unexpected or missing budget")
    return expected


def read_manifest(root, cell, identity, validation_ids):
    path = root / cell["manifest"]
    require(sha256(path) == cell["manifest_sha256"], f"{path}: manifest SHA-256 mismatch")
    manifest = read_json(path)
    repeat, seed, pct = identity
    check_fields(manifest, {"repeat": repeat, "sampling_seed": seed, "budget_pct": pct}, path)
    ids = manifest["impression_ids"]
    daily = manifest["by_day"]
    pool = {day: counts["eligible_impressions"] for day, counts in daily.items()}
    for day, count in pool.items():
        require(daily[day]["selected_impressions"] == (count * pct + 50) // 100, f"{path}: rounding")
    total = sum(pool.values())
    require(
        all(type(i) is int and i > 0 for i in ids)
        and len(set(ids)) == len(ids) == sum(d["selected_impressions"] for d in daily.values()) > 0
        and validation_ids.isdisjoint(ids),
        f"{path}: invalid training IDs",
    )
    check_fields(
        manifest,
        {"eligible_impressions": total, "selected_impressions": len(ids), "actual_fraction": len(ids) / total},
        path,
    )
    check_fields(cell, {k: v for k, v in manifest.items() if k not in ("impression_ids", "by_day")}, path)
    return set(ids), pool


def read_scores(root, result, metadata, users, version):
    path = root / result["per_impression"]
    table = pd.read_csv(path, sep="\t").set_index("impression_id").sort_index()
    require(table.index.equals(users.index), f"{path}: missing, extra or duplicate impression IDs")
    require(table.user_id.equals(users), f"{path}: user mismatch")
    values = table.ndcg_at_5.to_numpy(dtype=float)
    require(np.isfinite(values).all() and ((0 <= values) & (values <= 1)).all(), f"{path}: invalid NDCG")
    require(np.isclose(values.mean(), result["ndcg_at_5"], atol=1e-12, rtol=0), f"{path}: mean mismatch")
    prediction_path = root / result["predictions"]
    if version == SCHEMA_VERSION:
        require(
            result.get("predictions_sha256") == sha256(prediction_path),
            f"{prediction_path}: missing or mismatched SHA-256",
        )
    prediction = load_prediction(prediction_path)
    _, scores = ndcg_at_5(aligned_scores(metadata, prediction))
    require(np.allclose(values, scores.loc[users.index], atol=1e-12, rtol=0), f"{path}: prediction mismatch")
    return values


def load_run(root, *, allow_legacy):
    summary = read_json(root / "summary.json")
    version = summary["schema_version"]
    require(version in (1, SCHEMA_VERSION), f"Unsupported schema_version: {version}")
    require(
        version != 1 or allow_legacy,
        "Schema 1 lacks prediction SHA-256; use --allow-legacy for limited verification",
    )
    info = summary["validation"]
    config = read_json(root / info["config"])
    source = read_json(root / info["source"])
    hashes = source["file_sha256"]
    require(hashes.keys() == TRAIN_TSV_SHA256.keys(), "Missing source SHA-256")
    verified = hashes == TRAIN_TSV_SHA256
    check_fields(
        source,
        {
            "verified_official_train": verified,
            "input": "MIND-small official train" if verified else "unverified local TSVs",
        },
        "source",
    )
    check_fields(
        config,
        {
            "budget_percentages": list(BUDGETS),
            "rounding": ROUNDING,
            "context_impressions": 0,
            "model_seed": config["common_params"]["random_state"],
        },
        "config",
    )
    check_fields(
        info,
        {
            "model_seed": config["model_seed"],
            "verified_official_train": verified,
            "git_commit": read_json(root / info["environment"])["git_commit"],
            "all_predictions_match_candidate_keys_and_labels": True,
        },
        "validation",
    )
    parameters = {model: config["common_params"] | config[f"{model}_params"] for model in MODELS}
    objectives = {}
    for model, params in parameters.items():
        require(params["random_state"] == config["model_seed"] and "seed" not in params, "Model seed mismatch")
        check_fields(params, {"objective": OBJECTIVES[model]}, model)
        objectives[model] = params["objective"]
    metadata, users = validation_data(root, info)
    validation_ids = set(users.index)
    common = {
        k: info[k]
        for k in (
            "config",
            "source",
            "environment",
            "git_commit",
            "model_seed",
            "verified_official_train",
            "validation_ids_sha256",
            "validation_matrix_sha256",
        )
    }
    pairs, selections = {}, {}
    for key, identity in layout(summary, config).items():
        cell = summary["budgets"][key]
        _, seed, pct = identity
        ids, pool = read_manifest(root, cell, identity, validation_ids)
        if pct == 100:
            full_pool = pool
        else:
            require(pool == full_pool and ids <= selections[None, 100], f"{key}: different full pool")
            if pct == 30:
                require(selections[seed, 10] <= ids, f"{key}: non-nested budgets")
        selections[seed, pct] = ids
        results = cell["results"]
        require(set(results) == set(MODELS), f"{key}: incomplete model pair")
        pair = {}
        for model, link in results.items():
            path = root / link
            result = read_json(path)
            expected = common | {k: v for k, v in cell.items() if k != "results"}
            check_fields(
                result,
                expected
                | {
                    "model": model,
                    "parameters": parameters[model],
                    "features": FEATURES,
                    "train_groups": len(ids),
                    "validation_rows": len(metadata),
                },
                path,
            )
            for field, name in [
                ("per_impression", "ndcg_per_impression.tsv.gz"),
                ("predictions", "predictions.npz"),
            ]:
                require(root / result[field] == path.parent / name, f"{path}: wrong {field} link")
            pair[model] = read_scores(root, result, metadata, users, version)
        pairs[seed, pct] = pair
    return (
        pairs,
        users.to_numpy(),
        {
            "source": source,
            "runner_commit": info["git_commit"],
            "runner_schema_version": version,
            "predictions_sha256_verified": version == SCHEMA_VERSION,
            "objectives": objectives,
        },
    )


def resampled_means(sums, counts, indices):
    return sums[indices].sum(axis=1) / counts[indices].sum(axis=1)


def interval(contrast, users):
    unique, inverse, counts = np.unique(users, return_inverse=True, return_counts=True)
    sums = np.bincount(inverse, weights=contrast)
    rng = np.random.default_rng(20261211)
    values = np.empty(10_000)
    size = len(unique)
    batch = min(256, max(1, 1_000_000 // size))
    for start in range(0, len(values), batch):
        target = values[start : start + batch]
        indices = rng.integers(size, size=(len(target), size))
        target[:] = resampled_means(sums, counts, indices)
    return np.quantile(values, [0.025, 0.975], method="linear").tolist()


def summarize(pairs, users):
    gaps, cells = {}, []
    seeds = sorted(seed for seed, pct in pairs if pct == 10)
    for key in [(s, p) for s in seeds for p in (10, 30)] + [(None, 100)]:
        pair = pairs[key]
        gaps[key] = pair["ranker"] - pair["classifier"]
        cells.append(
            dict(
                sampling_seed=key[0],
                budget_pct=key[1],
                delta=gaps[key].mean(),
                **{m: pair[m].mean() for m in MODELS},
            )
        )
    full = gaps[None, 100]
    small = np.stack([gaps[s, 10] for s in seeds])
    contrast = full - small.mean(axis=0)
    by_seed = (full - small).mean(axis=1)
    difference = full.mean() - small.mean(axis=1).mean()
    require(np.allclose(contrast.mean(), [by_seed.mean(), difference], atol=1e-12, rtol=0), "Contrast mismatch")
    counts = np.unique(users, return_counts=True)[1]
    return {
        "cells": cells,
        "impressions": len(users),
        "users": len(counts),
        "repeated_users": int((counts > 1).sum()),
        "C": contrast.mean(),
        "C_by_seed": dict(zip(seeds, by_seed)),
        "C_min": by_seed.min(),
        "C_max": by_seed.max(),
        "mean_C_s": by_seed.mean(),
        "delta_difference": difference,
        "conditional_ci95": interval(contrast, users),
    }


def analyze(root, *, allow_legacy=False):
    pairs, users, provenance = load_run(root, allow_legacy=allow_legacy)
    return summarize(pairs, users) | provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-legacy", action="store_true", help="Allow schema 1 without prediction hashes")
    args = parser.parse_args()
    try:
        report = analyze(args.run, allow_legacy=args.allow_legacy)
    except (OSError, KeyError, ValueError, TypeError) as error:
        parser.error(f"Invalid post_pilot run: {error}")
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "analysis.json", report)


if __name__ == "__main__":
    main()
