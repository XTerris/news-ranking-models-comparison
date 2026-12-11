import re
from collections import Counter

import numpy as np
import pandas as pd

FEATURES = ["title_length_chars", "title_length_words", "history_length", "history_same_category_fraction"]


def build_table(rows, news):
    features, metadata = [], []
    for row in sorted(rows, key=lambda r: r.impression_id):
        categories = Counter(news[x].category for x in row.history if x in news and news[x].category)
        for news_id, label in sorted(zip(row.candidates, row.labels)):
            article = news.get(news_id)
            title = article.title if article else ""
            category = article.category if article else ""
            fraction = categories[category] / len(row.history) if category and row.history else 0.0
            features.append((len(title), len(title.split()), len(row.history), fraction))
            metadata.append((row.impression_id, row.user_id, news_id, row.time.isoformat(), label))
    frame = pd.DataFrame(metadata, columns=["impression_id", "user_id", "news_id", "time", "label"])
    matrix = np.asarray(features, dtype=np.float32)
    assert matrix.shape == (len(frame), len(FEATURES)) and np.isfinite(matrix).all()
    assert not frame.duplicated(["impression_id", "news_id"]).any()
    return matrix, frame


def save_matrix(path, matrix, frame):
    qid = frame.impression_id.to_numpy(dtype=np.int64)
    labels = frame.label.to_numpy(dtype=np.int32)
    _, starts, counts = np.unique(qid, return_index=True, return_counts=True)
    assert np.all(qid[:-1] <= qid[1:])
    assert counts.sum() == len(labels) == len(matrix)
    positive = np.add.reduceat(labels, starts)
    assert np.all(positive > 0) and np.all(positive < counts)
    np.savez(path, X=matrix, y=labels, qid=qid,
             news_id=frame.news_id.to_numpy(dtype=str), group_sizes=counts)


def save_table(directory, name, matrix, frame):
    save_matrix(directory / f"{name}.npz", matrix, frame)
    frame.to_csv(directory / f"{name}_metadata.tsv.gz", sep="\t", index=False)


def build_sensitivity_table(rows, news):
    """Append title vs supplied history Jaccard without fitting a vocabulary."""
    def tokens(news_id):
        if news_id not in news:
            return set()
        return set(re.findall(r"[^\W_]+", news[news_id].title.casefold()))

    matrix, frame = build_table(rows, news)
    histories = {row.impression_id: set().union(*(tokens(n) for n in row.history)) for row in rows}
    similarities = []
    for row in frame.itertuples():
        candidate = tokens(row.news_id)
        history = histories[row.impression_id]
        similarities.append(len(candidate & history) / max(1, len(candidate | history)))
    return np.column_stack((matrix, np.asarray(similarities, dtype=np.float32))), frame
