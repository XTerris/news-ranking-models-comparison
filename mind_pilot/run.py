import argparse
import csv
import importlib.metadata
import json
import os
import platform
import shlex
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

from .data import obtain_data, read_behaviors, read_news, sha256, slice_stats, split_and_sample, write_json
from .features import FEATURES, build_table, save_table
from .metrics import aligned_scores, load_prediction, ndcg_at_5


def prepare(raw, destination, config):
    destination.mkdir(parents=True)
    started = time.perf_counter()
    news, news_audit = read_news(raw / "news.tsv")
    rows, behavior_audit, excluded = read_behaviors(raw / "behaviors.tsv", news)
    selected, validation, early, split = split_and_sample(rows, config)
    parsing_seconds = time.perf_counter() - started
    audit = {"news": news_audit, "behaviors": behavior_audit, "split": split,
             "slices": {"eligible_early_pool": slice_stats(early), "train_10pct": slice_stats(selected), "validation": slice_stats(validation)},
             "shared_users_train_validation": len({r.user_id for r in selected} & {r.user_id for r in validation}),
             "feature_rules": {"columns": FEATURES, "empty_history": "length 0 and category fraction 0",
                               "unknown_news": "empty title and unknown category", "unknown_category": "fraction 0; unknown history entries stay in the denominator",
                               "history": "only the source row's supplied pre-impression history; no aggregation from other impressions",
                               "raw_ids_and_original_candidate_position_are_features": False}}
    with (destination / "exclusions.tsv").open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(["source_line", "impression_id", "reasons"])
        writer.writerows(excluded)
    started = time.perf_counter()
    for name, subset in (("train", selected), ("validation", validation)):
        (destination / f"{name}_ids.txt").write_text("".join(f"{row.impression_id}\n" for row in subset))
        matrix, frame = build_table(subset, news)
        save_table(destination, name, matrix, frame)
    feature_seconds = time.perf_counter() - started
    # Compare every selected early impression with its features in the full eligible stream.
    # Appending later events may not change any earlier feature.
    started = time.perf_counter()
    early_matrix, early_frame = build_table(selected, news)
    combined_matrix, combined_frame = build_table(selected + validation, news)
    is_early = combined_frame.impression_id.isin(early_frame.impression_id.unique()).to_numpy()
    leakage_pass = np.array_equal(early_matrix, combined_matrix[is_early]) and early_frame.equals(combined_frame.loc[is_early].reset_index(drop=True))
    if not leakage_pass:
        raise AssertionError("Future events changed features")
    write_json(destination / "checks.json", {"future_append_features_identical": leakage_pass,
                                             "tested_early_impressions": len(selected), "appended_future_impressions": len(validation),
                                             "sampling_ids_sha256": {name: sha256(destination / f"{name}_ids.txt") for name in ("train", "validation")}})
    write_json(destination / "audit.json", audit)
    write_json(destination / "config.json", config)
    write_json(destination / "preparation_timing.json", {"audit_and_split_seconds": parsing_seconds,
                                                        "feature_build_and_save_seconds": feature_seconds,
                                                        "leakage_check_seconds": time.perf_counter() - started,
                                                        "download_and_extraction_included": False})
    return audit


def environment(module="mind_pilot.run"):
    root = Path(__file__).resolve().parents[1]

    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()

    cpu = platform.processor()
    if sys.platform == "darwin":
        cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    sources = [*sorted((root / "mind_pilot").glob("*.py")), root / "config/pilot.json", root / "pyproject.toml", root / "uv.lock"]
    return {"python": sys.version, "libraries": {name: importlib.metadata.version(name) for name in ("numpy", "pandas", "scikit-learn", "scipy", "xgboost", "psutil")},
            "cpu": cpu, "ram_bytes": psutil.virtual_memory().total, "logical_cpus": psutil.cpu_count(), "physical_cores": psutil.cpu_count(logical=False),
            "platform": platform.platform(), "git_commit": git("rev-parse", "HEAD"), "git_status": git("status", "--porcelain"),
            "source_sha256": {str(path.relative_to(root)): sha256(path) for path in sources},
            "command": shlex.join([sys.executable, "-m", module, *sys.argv[1:]])}


def compare_prepared(first, second):
    result = {}
    for name in ("train", "validation"):
        result[f"{name}_ids_equal"] = (first / f"{name}_ids.txt").read_bytes() == (second / f"{name}_ids.txt").read_bytes()
        with np.load(first / f"{name}.npz", allow_pickle=False) as a, np.load(second / f"{name}.npz", allow_pickle=False) as b:
            result[f"{name}_arrays_equal"] = set(a.files) == set(b.files) and all(np.array_equal(a[key], b[key]) for key in a.files)
    if not all(result.values()):
        raise AssertionError("Preparation is not repeatable")
    return result


def make_report(output, summary, audit):
    env = summary["environment"]
    rows = ["# MIND-small: CPU pilot, one 10% budget", "",
            "Diagnostic on an internal late validation from official train; this is not a final paper result or a multi-budget comparison.", "",
            f"Code commit: `{env['git_commit']}`; working tree at launch: `{env['git_status'] or 'clean'}`.",
            f"Command: `{env['command']}`.", "",
            f"Source: [{summary['source']['dataset']}]({summary['source']['source_page']}); [download mirror]({summary['source']['download_url']}).",
            summary["source"]["source_note"],
            f"Archive SHA-256: `{summary['source']['archive_sha256']}`. Official dev was neither downloaded nor used.", "",
            f"Validation boundary: `{audit['split']['validation_start']}` (source time, timezone unspecified). The last observed day, 2019-11-14, is reserved in full.",
            f"Actual impression budget: {audit['split']['actual_fraction']:.8%}. {audit['split']['rounding']}.",
            "Context: none. Train and validation impression IDs are disjoint and max(train time) < min(validation time).", "",
            "| Slice | Users | Impressions | Candidates | Clicks | First time | Last time |",
            "|---|---:|---:|---:|---:|---|---|"]
    for name, stats in audit["slices"].items():
        rows.append(f"| {name} | {stats['users']} | {stats['impressions']} | {stats['candidates']} | {stats['clicks']} | {stats['time_min']} | {stats['time_max']} |")
    rows += ["", f"Audit: {audit['behaviors']['rows']} behavior rows, {audit['behaviors']['excluded_rows']} excluded whole impressions; reasons: `{audit['behaviors']['exclusion_reason_counts']}`.",
             f"Empty histories (valid): {audit['behaviors']['empty_history_parseable_rows']}. Candidate/news and history/news coverage, missing fields and duplicates are in `repeat_1/prepared/audit.json`.", "",
             "Features: " + ", ".join(f"`{name}`" for name in FEATURES) + ".",
             "Missing titles have length 0. Empty history gives length and category fraction 0. Unknown categories do not match; unknown history entries remain in the denominator. No IDs, positions, labels, learned vocabulary or global event statistics enter the features.",
             "Parameters were fixed before metrics: CPU hist, 200 trees, depth 4, learning rate 0.05, seed 42, 4 threads. Full parameters and dependency versions are saved beside this report.",
             "Ranker uses mean pair sampling with 4 pairs per sample. Its ndcg@5 eval metric does not restrict the training objective to the first five positions. No early stopping, tuning or validation-based model selection.", "",
             "| Model | NDCG@5, run 1 | NDCG@5, run 2 | Fit seconds 1 / 2 | Peak RSS MiB 1 / 2 |",
             "|---|---:|---:|---:|---:|"]
    for model in ("classifier", "ranker"):
        a, b = [run[model] for run in summary["runs"]]
        rows.append(f"| {model} | {a['ndcg_at_5']:.12f} | {b['ndcg_at_5']:.12f} | {a['fit_seconds']:.4f} / {b['fit_seconds']:.4f} | {a['peak_process_rss_mib']:.2f} / {b['peak_process_rss_mib']:.2f} |")
    rows += ["", f"Ranker − classifier: **{summary['delta_rank_minus_classifier']:+.12f}**.",
             "NDCG@5 is the unweighted mean over impressions with binary gains. Equal scores use ascending SHA-256 of UTF-8 compact JSON [string impression ID, string news ID], independently of labels; lexical news ID is a collision fallback.", "",
             f"Repeat checks: `{json.dumps(summary['repeat_checks'], sort_keys=True)}`.",
             "Both candidate sets and labels are checked by (impression_id, news_id), with unique keys and finite scores. Feature leakage check appends every validation impression to selected early impressions and compares all early feature values and metadata.", "",
             f"Hardware: {env['cpu']}, {env['ram_bytes'] / 1024**3:.0f} GiB RAM, {env['logical_cpus']} logical CPUs; 4 threads used. Python {platform.python_version()}, XGBoost {env['libraries']['xgboost']}.",
             "Models run sequentially in separate fresh processes with identical thread environment. Fit time excludes feature loading; peak RSS uses resource.getrusage(RUSAGE_SELF).ru_maxrss for the full worker lifetime, including imports, feature loading, fit, prediction and model save. Timings are local diagnostic measurements, not controlled performance benchmarks.", ""]
    for index, timing in enumerate(summary["preparation"], 1):
        rows.append(f"Preparation run {index}: audit/split {timing['audit_and_split_seconds']:.3f}s; feature build/save {timing['feature_build_and_save_seconds']:.3f}s; leakage check {timing['leakage_check_seconds']:.3f}s. Download and extraction excluded.")
    rows += ["", "Local-only artifacts: raw data, source hashes, full audits and exclusion lists, train/validation ID lists, metadata, feature matrices, predictions, per-impression metrics, models and saved booster configs. `data/` and `runs/` are ignored by Git; no raw user logs are published.", ""]
    (output / "REPORT.md").write_text("\n".join(rows))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("config/pilot.json"))
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("runs/pilot"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if config["repeats"] != 2 or config["budget_fraction"] != 0.1:
        raise ValueError("This pilot requires two repeats at one 10% budget")
    args.output.mkdir(parents=True, exist_ok=False)
    source = obtain_data(args.raw)
    write_json(args.output / "source.json", source)
    env = environment()
    write_json(args.output / "environment.json", env)
    write_json(args.output / "config.json", config)
    worker_env = os.environ | {key: str(config["common_params"]["n_jobs"]) for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}
    runs, preparation, predictions = [], [], []
    checks = {}
    for repeat in range(1, 3):
        print(f"Preparing repeat {repeat}", flush=True)
        root = args.output / f"repeat_{repeat}"
        prepared = root / "prepared"
        audit = prepare(args.raw, prepared, config)
        preparation.append(json.loads((prepared / "preparation_timing.json").read_text()))
        if repeat == 2:
            checks.update(compare_prepared(args.output / "repeat_1/prepared", prepared))
        metadata = pd.read_csv(prepared / "validation_metadata.tsv.gz", sep="\t", dtype={"news_id": str})
        run, score_frames = {}, {}
        for model in ("classifier", "ranker"):
            target = root / model
            print(f"Training {model}, repeat {repeat}", flush=True)
            subprocess.run([sys.executable, "-m", "mind_pilot.worker", "--prepared", str(prepared), "--output", str(target), "--model", model], check=True, env=worker_env)
            prediction = aligned_scores(metadata, load_prediction(target / "predictions.npz"))
            metric, per_impression = ndcg_at_5(prediction)
            per_impression.to_csv(target / "ndcg_per_impression.tsv.gz", sep="\t")
            measurement = json.loads((target / "measurement.json").read_text())
            run[model] = measurement | {"ndcg_at_5": metric}
            write_json(target / "result.json", run[model])
            score_frames[model] = prediction
            print(f"{model} NDCG@5={metric:.12f}", flush=True)
        runs.append(run)
        predictions.append(score_frames)
    for model in ("classifier", "ranker"):
        first = predictions[0][model].sort_values(["impression_id", "news_id"])
        second = predictions[1][model].sort_values(["impression_id", "news_id"])
        assert first[["impression_id", "news_id", "label"]].reset_index(drop=True).equals(second[["impression_id", "news_id", "label"]].reset_index(drop=True))
        a, b = first.score.to_numpy(), second.score.to_numpy()
        checks[model] = {"scores_bitwise_equal": a.dtype == b.dtype and a.tobytes() == b.tobytes(),
                         "max_abs_score_difference": float(np.max(np.abs(a - b))),
                         "scores_within_tolerance": bool(np.allclose(a, b, atol=config["score_atol"], rtol=config["score_rtol"])),
                         "atol": config["score_atol"], "rtol": config["score_rtol"],
                         "metrics_equal": runs[0][model]["ndcg_at_5"] == runs[1][model]["ndcg_at_5"]}
        if not checks[model]["scores_within_tolerance"] or not checks[model]["metrics_equal"]:
            raise AssertionError(f"{model} is not repeatable: {checks[model]}")
    summary = {"environment": env, "source": source, "config": config, "runs": runs, "preparation": preparation,
               "repeat_checks": checks, "delta_rank_minus_classifier": runs[0]["ranker"]["ndcg_at_5"] - runs[0]["classifier"]["ndcg_at_5"]}
    write_json(args.output / "summary.json", summary)
    make_report(args.output, summary, audit)
    print(f"Complete: {args.output / 'REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
