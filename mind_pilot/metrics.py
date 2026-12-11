import hashlib
import json

import numpy as np
import pandas as pd

KEYS = ["impression_id", "news_id"]


def tie_key(impression_id, news_id):
    pair = json.dumps([str(impression_id), str(news_id)], ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(pair.encode("utf-8")).hexdigest()


def aligned_scores(metadata, prediction):
    if prediction.duplicated(KEYS).any() or metadata.duplicated(KEYS).any():
        raise ValueError("Duplicate prediction or metadata keys")
    joined = metadata.merge(prediction, on=KEYS, how="outer", validate="one_to_one", indicator=True, suffixes=("", "_pred"))
    if not joined._merge.eq("both").all() or not joined.label.eq(joined.label_pred).all():
        raise ValueError("Candidate sets or labels differ")
    if not np.isfinite(joined.score).all():
        raise ValueError("Nonfinite scores")
    return joined.drop(columns=["_merge", "label_pred"])


def ndcg_at_5(frame):
    work = frame[[*KEYS, "label", "score"]].copy()
    if work.duplicated(KEYS).any() or not work.label.isin([0, 1]).all() or not np.isfinite(work.score).all():
        raise ValueError("Invalid metric inputs")
    work["tie"] = [tie_key(i, n) for i, n in zip(work.impression_id, work.news_id)]
    # news_id is only a deterministic final fallback in the event of a SHA-256 collision.
    work = work.sort_values(["impression_id", "score", "tie", "news_id"], ascending=[True, False, True, True])
    position = work.groupby("impression_id", sort=False).cumcount().to_numpy()
    gain = np.where(position < 5, work.label.to_numpy() / np.log2(position + 2), 0.0)
    dcg = pd.Series(gain, index=work.impression_id).groupby(level=0).sum()
    clicks = work.groupby("impression_id").label.sum().clip(upper=5).astype(int)
    discount_sums = np.r_[0.0, np.cumsum(1.0 / np.log2(np.arange(2, 7)))]
    if (clicks == 0).any():
        raise ValueError("NDCG pilot requires a clicked candidate in every impression")
    per_impression = dcg / discount_sums[clicks.to_numpy()]
    return float(per_impression.mean()), per_impression.rename("ndcg_at_5")


def load_prediction(path):
    with np.load(path, allow_pickle=False) as data:
        return pd.DataFrame({"impression_id": data["qid"], "news_id": data["news_id"],
                             "label": data["y"], "score": data["score"]})
