from datetime import datetime

from mind_pilot.budgets import budget_manifests
from mind_pilot.data import Impression


def test_nested_daily_samples_are_stable_under_reordering():
    days = {12: set(range(1, 16)), 13: set(range(16, 41))}
    rows = [
        Impression(i, "U1", datetime(2019, 11, day), (), ("N1", "N2"), (1, 0))
        for day, ids in days.items() for i in ids
    ]
    manifests = list(budget_manifests(rows, [42, 43]))
    assert manifests == list(budget_manifests(reversed(rows), [42, 43]))
    assert len(manifests) == 5
    samples = {}
    for item in manifests:
        ids = item["impression_ids"]
        assert len(set(ids)) == len(ids) == item["selected_impressions"]
        samples[item["sampling_seed"], item["budget_pct"]] = set(ids)

    full = samples[None, 100]
    assert full == days[12] | days[13]
    for seed in (42, 43):
        small, medium = samples[seed, 10], samples[seed, 30]
        assert (len(small), len(medium), len(full)) == (5, 13, 40)
        for day, sizes in [(12, (2, 5, 15)), (13, (3, 8, 25))]:
            a, b, c = (sample & days[day] for sample in (small, medium, full))
            assert a <= b <= c
            assert (len(a), len(b), len(c)) == sizes
    for budget in (10, 30):
        assert samples[42, budget] != samples[43, budget]
