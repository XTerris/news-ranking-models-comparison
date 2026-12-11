import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from .budgets import BUDGETS, ROUNDING, budget_manifests
from .data import TRAIN_TSV_SHA256, read_behaviors, read_news, sha256, slice_stats, temporal_split, write_json
from .features import build_table, save_matrix, save_table
from .metrics import aligned_scores, load_prediction, ndcg_at_5
from .run import environment

SCHEMA_VERSION = 2
MODELS = ("classifier", "ranker")


def fit_pair(output, target, train_file, validation, users, worker_env, provenance):
    results = {}
    for model in MODELS:
        model_dir = target / model
        subprocess.run([sys.executable, "-m", "mind_pilot.worker", "--prepared", str(output),
                        "--train-file", str(train_file), "--output", str(model_dir), "--model", model],
                       check=True, env=worker_env)
        prediction_file = model_dir / "predictions.npz"
        prediction = aligned_scores(validation, load_prediction(prediction_file))
        metric, per_impression = ndcg_at_5(prediction)
        per_impression_file = model_dir / "ndcg_per_impression.tsv.gz"
        per_impression.to_frame().join(users, validate="one_to_one")[
            ["user_id", "ndcg_at_5"]
        ].to_csv(per_impression_file, sep="\t")
        measurement = json.loads((model_dir / "measurement.json").read_text())
        result_file = model_dir / "result.json"
        write_json(result_file, measurement | provenance | {
            "predictions": str(prediction_file.relative_to(output)),
            "predictions_sha256": sha256(prediction_file),
            "per_impression": str(per_impression_file.relative_to(output)),
            "ndcg_at_5": metric,
        })
        results[model] = str(result_file.relative_to(output))
    return results


def input_provenance(raw, allow_unverified=False):
    file_hashes = {name: sha256(raw / name) for name in TRAIN_TSV_SHA256}
    verified = file_hashes == TRAIN_TSV_SHA256
    if not verified and not allow_unverified:
        raise ValueError("Input SHA-256 does not match official MIND-small train; "
                         "use --allow-unverified-input only for toy data or a known local train slice")
    return {"input": "MIND-small official train" if verified else "unverified local TSVs",
            "verified_official_train": verified, "file_sha256": file_hashes}


def run(raw, output, config, sampling_seeds, *, allow_unverified=False):
    if not sampling_seeds or any(seed < 0 for seed in sampling_seeds) or len(set(sampling_seeds)) != len(sampling_seeds):
        raise ValueError("Provide distinct nonnegative sampling seeds")
    common = config["common_params"]
    model_seed = common["random_state"]
    states = [common | config[f"{model}_params"] for model in MODELS]
    if any("seed" in params for params in states):
        raise ValueError("Use random_state, not its XGBoost alias seed")
    if any(type(params["random_state"]) is not int or params["random_state"] != model_seed for params in states):
        raise ValueError("Both objectives must use the same fixed integer model seed")
    source = input_provenance(raw, allow_unverified)
    env = environment(module="mind_pilot.post_pilot")
    output.mkdir(parents=True, exist_ok=False)
    config = {key: config[key] for key in ("validation_start", "min_validation_impressions",
                                          "common_params", "classifier_params", "ranker_params")}
    repeats = [{"repeat": i, "sampling_seed": seed, "budgets": {}} for i, seed in enumerate(sampling_seeds, 1)]
    write_json(output / "config.json", config | {
        "budget_percentages": BUDGETS, "rounding": ROUNDING, "model_seed": model_seed,
        "sampling_seeds": sampling_seeds, "context_impressions": 0,
    })
    write_json(output / "environment.json", env)
    write_json(output / "source.json", source)
    news, news_audit = read_news(raw / "news.tsv")
    rows, behavior_audit, _ = read_behaviors(raw / "behaviors.tsv", news)
    early, validation, _ = temporal_split(rows, config)
    write_json(output / "audit.json", {
        "news": news_audit, "behaviors": behavior_audit, "eligible_early_pool": slice_stats(early),
        "validation": slice_stats(validation), "context_impressions": 0,
    })
    train_matrix, train_frame = build_table(early, news)
    validation_matrix, validation_frame = build_table(validation, news)
    save_table(output, "validation", validation_matrix, validation_frame)
    users = validation_frame[["impression_id", "user_id"]].drop_duplicates().set_index("impression_id")
    validation_ids = output / "validation_ids.txt"
    validation_ids.write_text("".join(f"{impression_id}\n" for impression_id in users.index))
    provenance = {
        "config": "config.json", "environment": "environment.json", "git_commit": env["git_commit"],
        "source": "source.json", "verified_official_train": source["verified_official_train"], "model_seed": model_seed,
        "validation_ids_sha256": sha256(validation_ids), "validation_matrix_sha256": sha256(output / "validation.npz"),
    }
    worker_env = os.environ | {key: str(common["n_jobs"]) for key in (
        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
    )}
    budgets = {}
    for manifest in budget_manifests(early, sampling_seeds):
        budget, repeat = manifest["budget_pct"], manifest["repeat"]
        key = f"repeat_{repeat}/budget_{budget}pct" if repeat is not None else "shared/budget_100pct"
        print(f"Training both objectives: {key}", flush=True)
        target = output / key
        target.mkdir(parents=True)
        manifest_path = target / "manifest.json"
        write_json(manifest_path, manifest)
        cell = {name: value for name, value in manifest.items() if name not in ("impression_ids", "by_day")}
        cell.update(manifest=str(manifest_path.relative_to(output)), manifest_sha256=sha256(manifest_path))
        if not manifest["impression_ids"]:
            raise ValueError(f"Budget rounded to zero training impressions: {key}")
        with TemporaryDirectory(dir=output, prefix=".training-") as temp:
            train_file = Path(temp) / "train.npz"
            if budget == 100:
                save_matrix(train_file, train_matrix, train_frame)
            else:
                selected = train_frame.impression_id.isin(manifest["impression_ids"]).to_numpy()
                save_matrix(train_file, train_matrix[selected], train_frame.loc[selected, ["impression_id", "news_id", "label"]])
            budgets[key] = cell | {"results": fit_pair(output, target, train_file, validation_frame, users,
                                                       worker_env, provenance | cell)}
        repeats_for_budget = repeats if repeat is None else [repeats[repeat - 1]]
        for logical in repeats_for_budget:
            logical["budgets"][str(budget)] = key

    write_json(output / "summary.json", {
        "schema_version": SCHEMA_VERSION, "repeats": repeats, "budgets": budgets, "validation": provenance | {
            "ids": validation_ids.name, "metadata": "validation_metadata.tsv.gz",
            "impressions": len(validation), "candidates": len(validation_frame),
            "all_predictions_match_candidate_keys_and_labels": True,
        },
    })
    print(f"Complete: {output / 'summary.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Paired CPU fits at nested budgets of whole train impressions")
    parser.add_argument("--raw", type=Path, required=True, help="Directory with already extracted train news.tsv and behaviors.tsv")
    parser.add_argument("--output", type=Path, required=True, help="New directory for local artifacts (use runs/)")
    parser.add_argument("--config", type=Path, default=Path("config/pilot.json"), help="Base split and model parameters")
    parser.add_argument("--sampling-seeds", type=int, nargs="+", required=True, help="One distinct nonnegative seed per repeat")
    parser.add_argument("--allow-unverified-input", action="store_true", help="Allow toy TSVs or an unverified local train slice")
    args = parser.parse_args()
    run(args.raw, args.output, json.loads(args.config.read_text()), args.sampling_seeds,
        allow_unverified=args.allow_unverified_input)


if __name__ == "__main__":
    main()
