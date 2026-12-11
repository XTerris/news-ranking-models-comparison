from dataclasses import replace
from datetime import datetime
from math import log2

import numpy as np
import pandas as pd
import pytest

from mind_pilot.data import Impression, News, parse_impression, read_behaviors, split_and_sample
from mind_pilot.features import FEATURES, build_sensitivity_table, build_table, save_table
from mind_pilot.metrics import aligned_scores, ndcg_at_5, tie_key


def impression(i=1, day=10, history=("N1",)):
    return Impression(i, "U1", datetime(2019, 11, day, 12), history, ("N2", "N3"), (1, 0))


def metric_frame(labels, scores, group=1):
    return pd.DataFrame({"impression_id": group, "news_id": [f"N{i}" for i in range(len(labels))], "label": labels, "score": scores})


def test_ndcg_toy_and_macro_average():
    first = metric_frame([1, 0], [2, 1])
    second = metric_frame([1, 0, 0, 0, 0, 0], [0, 1, -1, -2, -3, -4], group=2)
    assert ndcg_at_5(first)[0] == 1
    assert ndcg_at_5(second)[0] == pytest.approx(1 / log2(3))
    assert ndcg_at_5(pd.concat([first, second]))[0] == pytest.approx((1 + 1 / log2(3)) / 2)
    assert ndcg_at_5(metric_frame([1, 1, 0], [3, 2, 1]))[0] == 1
    assert ndcg_at_5(metric_frame([1, 0, 0, 0, 0, 0], [0, 1, 2, 3, 4, 5]))[0] == 0


def test_ties_ignore_input_order_and_labels():
    frame = metric_frame([1, 0, 0], [1, 1, 1])
    assert ndcg_at_5(frame)[0] == ndcg_at_5(frame.iloc[::-1])[0]
    assert tie_key("1", "N23") != tie_key("12", "N3")
    assert tie_key(1, "N23") == tie_key("1", "N23")


def test_prediction_alignment_rejects_missing_extra_and_bad_labels():
    metadata = metric_frame([1, 0], [1, 0]).drop(columns="score")
    prediction = metric_frame([1, 0], [2, 1])
    assert aligned_scores(metadata, prediction.iloc[::-1]).score.tolist() == [2, 1]
    for bad in (prediction.iloc[:1], pd.concat([prediction, prediction.iloc[:1]]), prediction.assign(label=[0, 0]), prediction.assign(score=[np.nan, 0])):
        with pytest.raises(ValueError):
            aligned_scores(metadata, bad)


def test_empty_history_valid_broken_history_invalid():
    row = parse_impression(["1", "U1", "11/10/2019 1:00:00 PM", "", "N2-1 N3-0"])
    assert row.history == ()
    for history, candidates in (("broken", "N2-1 N3-0"), ("", "N2-2 N3-0"), ("", "")):
        with pytest.raises(ValueError):
            parse_impression(["1", "U1", "11/10/2019 1:00:00 PM", history, candidates])


def test_audit_excludes_entire_impressions(tmp_path):
    path = tmp_path / "behaviors.tsv"
    path.write_text("1\tU1\t11/10/2019 1:00:00 PM\t\tN2-1 N3-0\n"
                    "2\tU1\t11/10/2019 1:00:00 PM\tN99\tN2-1 N3-0 N2-0\n"
                    "3\tU1\t11/10/2019 1:00:00 PM\t\tN2-1 N3-2\n"
                    "4\tU1\t11/10/2019 1:00:00 PM\t\tN2-1 N3-0\n"
                    "4\tU1\t11/10/2019 1:00:00 PM\t\tN2-1 N3-0\n"
                    "5\tU1\t11/10/2019 1:00:00 PM\t\tN2-1\n")
    rows, audit, exclusions = read_behaviors(path, {"N2": News("a", "title"), "N3": News("b", "title")})
    assert [r.impression_id for r in rows] == [1]
    assert len(exclusions) == audit["excluded_rows"] == 5
    assert audit["exclusion_reason_counts"] == {"invalid_candidate_or_label": 1, "duplicate_candidate_in_impression": 1, "duplicate_impression_id": 2, "no_nonclick": 1}
    assert audit["history_news_coverage"]["missing_references"] == 1


def test_sample_whole_impressions_and_temporal_boundary():
    rows = [impression(i + 1, 10 + i // 100) for i in range(400)] + [impression(1000, 14)]
    config = {"seed": 42, "budget_fraction": 0.1, "validation_start": "2019-11-14T00:00:00", "min_validation_impressions": 1}
    selected, validation, early, audit = split_and_sample(rows, config)
    other, *_ = split_and_sample(list(reversed(rows)), config)
    assert [r.impression_id for r in selected] == [r.impression_id for r in other]
    assert len(selected) == 40 and len(early) == 400
    assert all(len(r.candidates) == 2 for r in selected)
    assert all(day["selected"] == 10 for day in audit["by_day"].values())
    assert max(r.time for r in selected) < min(r.time for r in validation)
    assert not {r.impression_id for r in selected} & {r.impression_id for r in validation}


def test_features_empty_unknown_and_future_append(tmp_path):
    news = {"N1": News("a", "one"), "N2": News("a", "two words"), "N3": News("", "")}
    early = [impression(20, history=("N1", "N99")), impression(10, history=())]
    matrix, metadata = build_table(early, news)
    combined, combined_meta = build_table(early + [impression(100, 14, ("N3", "N3"))], news)
    mask = combined_meta.impression_id.isin([10, 20]).to_numpy()
    assert np.array_equal(matrix, combined[mask])
    assert matrix.tolist() == [[9, 2, 0, 0], [0, 0, 0, 0], [9, 2, 2, 0.5], [0, 0, 2, 0]]
    assert not set(FEATURES) & {"impression_id", "news_id", "user_id", "label", "qid", "position"}
    reversed_row = replace(early[0], candidates=("N3", "N2"), labels=(0, 1))
    assert np.array_equal(build_table([early[0]], news)[0], build_table([reversed_row], news)[0])
    save_table(tmp_path, "train", matrix, metadata)
    with np.load(tmp_path / "train.npz") as saved:
        assert saved["qid"].tolist() == [10, 10, 20, 20]
        assert saved["y"].tolist() == [1, 0, 1, 0]
        assert saved["group_sizes"].tolist() == [2, 2]


def test_text_sensitivity_preserves_candidates_and_past_features():
    news = {'N1': News('a', 'One TWO two'), 'N2': News('a', 'two-three!'), 'N3': News('b', '')}
    rows = [impression(), impression(2, history=())]
    base, frame = build_table(rows, news)
    extended, extended_frame = build_sensitivity_table(rows, news)
    assert frame.equals(extended_frame)
    np.testing.assert_array_equal(base, extended[:, :4])
    np.testing.assert_allclose(extended[:, 4], [1 / 3, 0, 0, 0])
    later = replace(impression(3, day=11), candidates=('N4', 'N1'))
    for build, expected in [(build_table, base), (build_sensitivity_table, extended)]:
        matrix, combined = build(rows + [later], news | {'N4': News('a', 'three')})
        assert combined.iloc[:len(frame)].equals(frame)
        np.testing.assert_array_equal(matrix[:len(frame)], expected)
