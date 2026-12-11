import argparse
import resource
import sys
import time
from pathlib import Path

import numpy as np
import xgboost as xgb

from .data import write_json
from .features import FEATURES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--train-file", type=Path, help="Use a different training matrix with the shared validation")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=["classifier", "ranker"], required=True)
    args = parser.parse_args()
    import json
    config = json.loads((args.prepared / "config.json").read_text())
    started = time.perf_counter()
    with (np.load(args.train_file or args.prepared / "train.npz", allow_pickle=False) as train,
          np.load(args.prepared / "validation.npz", allow_pickle=False) as validation):
        X, y, qid = train["X"], train["y"], train["qid"]
        X_val, y_val, qid_val, news_val = validation["X"], validation["y"], validation["qid"], validation["news_id"]
        _, starts, counts = np.unique(qid, return_index=True, return_counts=True)
        assert np.all(qid[:-1] <= qid[1:]) and np.array_equal(counts, train["group_sizes"])
        assert len(y) == len(qid) == len(X) == counts.sum()
        clicks = np.add.reduceat(y, starts)
        assert np.all(clicks > 0) and np.all(clicks < counts)
    loading_seconds = time.perf_counter() - started
    params = config["common_params"] | config[f"{args.model}_params"]
    model = xgb.XGBClassifier(**params) if args.model == "classifier" else xgb.XGBRanker(**params)
    started = time.perf_counter()
    model.fit(X, y, **({"qid": qid} if args.model == "ranker" else {}))
    fit_seconds = time.perf_counter() - started
    started = time.perf_counter()
    scores = model.predict_proba(X_val)[:, 1] if args.model == "classifier" else model.predict(X_val)
    predict_seconds = time.perf_counter() - started
    assert np.isfinite(scores).all()
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez(args.output / "predictions.npz", qid=qid_val, news_id=news_val, y=y_val, score=scores)
    model.save_model(args.output / "model.ubj")
    (args.output / "booster_config.json").write_text(model.get_booster().save_config() + "\n")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_bytes = peak if sys.platform == "darwin" else peak * 1024
    write_json(args.output / "measurement.json", {
        "model": args.model, "fit_seconds": fit_seconds, "predict_seconds": predict_seconds,
        "feature_loading_seconds": loading_seconds, "peak_process_rss_bytes": peak_bytes,
        "peak_process_rss_mib": peak_bytes / 1024 ** 2,
        "memory_method": "resource.getrusage(RUSAGE_SELF).ru_maxrss; full fresh worker process including imports, feature loading, fit, prediction and model save",
        "fit_timer_includes_feature_loading": False, "parameters": params, "features": FEATURES,
        "train_groups": len(counts), "train_rows": len(y), "validation_rows": len(y_val),
    })


if __name__ == "__main__":
    main()
