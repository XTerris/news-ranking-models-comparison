"""Use the published worker and checkpoint path on a synthetic corpus."""

import sys
from pathlib import Path
from datetime import datetime
import numpy as np
import mac_grid as grid
import v3 as m
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

if __name__ == "__main__":
    root = Path(sys.argv[1])
    news = {"a": ("1", "News one"), "b": ("2", "Today"), "c": ("2", "News two")}
    rows = [
        (
            i,
            str(i % 7),
            datetime(2020, 1, 1),
            (),
            tuple("abc"),
            frozenset(["abc"[i % 3]]),
        )
        for i in range(80)
    ]
    grid.cache = root / "cache"
    t = m.table(rows, news)
    v = m.table(rows, news, True)
    m.matrices = lambda dataset: (t, v)
    grid.prepare("mind")
    idx = np.arange(60)
    tasks = [(k, idx) for k in m.PLAN[:2]]
    with ProcessPoolExecutor(
        max_workers=2,
        mp_context=get_context("spawn"),
        initializer=grid.init,
        initargs=("mind", root, "synthetic"),
    ) as pool:
        list(pool.map(grid.train, tasks))
    for k, _ in tasks:
        m.load_job(root / "jobs", k, "synthetic", True, m.info_for(t, v, idx))
