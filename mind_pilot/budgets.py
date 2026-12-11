from collections import defaultdict

import numpy as np

PARTIAL_BUDGETS = (10, 30)
BUDGETS = (*PARTIAL_BUDGETS, 100)
ROUNDING = "Per calendar day: (eligible_impressions * budget_pct + 50) // 100"


def budget_manifests(rows, sampling_seeds):
    by_day = defaultdict(list)
    for row in rows:
        by_day[row.time.date().isoformat()].append(row.impression_id)
    pools = {day: sorted(ids) for day, ids in sorted(by_day.items())}
    counts = {day: len(ids) for day, ids in pools.items()}
    eligible = sum(counts.values())

    def manifest(budget_pct, repeat, sampling_seed, ids, selected_by_day):
        return {
            "repeat": repeat, "sampling_seed": sampling_seed, "budget_pct": budget_pct,
            "eligible_impressions": eligible, "selected_impressions": len(ids),
            "actual_fraction": len(ids) / eligible,
            "by_day": {day: {"eligible_impressions": counts[day], "selected_impressions": n}
                       for day, n in selected_by_day.items()},
            "impression_ids": sorted(ids),
        }

    for repeat, seed in enumerate(sampling_seeds, 1):
        rng = np.random.default_rng(seed)
        selections = {budget: [] for budget in PARTIAL_BUDGETS}
        daily = {budget: {} for budget in PARTIAL_BUDGETS}
        for day, pool in pools.items():
            permutation = rng.permutation(pool).tolist()
            for budget in PARTIAL_BUDGETS:
                count = (len(pool) * budget + 50) // 100
                selections[budget].extend(permutation[:count])
                daily[budget][day] = count
        for budget in PARTIAL_BUDGETS:
            yield manifest(budget, repeat, seed, selections[budget], daily[budget])

    # No sampling repeat owns the complete pool.
    yield manifest(100, None, None, [i for pool in pools.values() for i in pool], counts)
