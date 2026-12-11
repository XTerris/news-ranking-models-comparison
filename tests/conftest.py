import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture(scope="module")
def config():
    params = json.loads((Path(__file__).resolve().parents[1] / "config/pilot.json").read_text())
    params["common_params"].update(random_state=7, n_jobs=1, n_estimators=4)
    params.update(validation_start="2019-11-14T00:00:00", min_validation_impressions=3)
    return params


@pytest.fixture(scope="module")
def synthetic_data():
    return write_data


def write_data(tmp_path):
    (tmp_path / "news.tsv").write_text(
        "".join(f"N{i}\tc{i % 2}\tsub\t{'word ' * i}\tabstract\turl\t[]\t[]\n" for i in range(1, 8))
    )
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


@pytest.fixture
def candidates(tmp_path, synthetic_data):
    return synthetic_data(tmp_path)
