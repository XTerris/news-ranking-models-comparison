import v3 as m
from pathlib import Path
import numpy as np
import json
import hashlib
import itertools
import sys

if not __debug__:
    raise RuntimeError("Run without -O")
p = Path(__file__).resolve().parents[3] / "results/news-ranking"
r = Path(sys.argv[1])


def h(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


v = json.loads((r / "verified.json").read_bytes())["payload"]
c = json.loads((p / "provenance.json").read_bytes())["original_files_sha256"]
assert (
    h(r / "run_manifest.jsonl") == v["manifest"] == c["experiment/run_manifest.jsonl"]
)

records = [
    json.loads(line) for line in (r / "run_manifest.jsonl").read_text().splitlines()
]
expected = {
    (d, b, s, library, f, t)
    for d, library, f, t in itertools.product(
        ["mind", "eb"], ["xgb", "cat"], ["F0", "F1"], ["cls", "rank"]
    )
    for b, s in (
        [(b, s) for b in (10, 25, 50, 75) for s in range(42, 47)] + [(100, None)]
    )
}
assert len(records) == 336 and {tuple(x["key"]) for x in records} == expected
for x in records:
    file = r / "jobs" / "_".join(map(str, x["key"]))
    assert (
        x["host"]["platform"].startswith("macOS")
        and x["audit"] == v["audit"]
        and x["config"] == v["config"]
        and h(file.with_suffix(".npy")) == x["sha256"]
    )
    assert json.loads(file.with_suffix(".json").read_bytes())["payload"] == x
for d in ["mind", "eb"]:
    for b in [10, 25, 50, 75, 100]:
        vals = [x["info"] for x in records if x["key"][:2] == [d, b]]
        print(
            d,
            b,
            vals[0]["groups"],
            min(x["candidates"] for x in vals),
            max(x["candidates"] for x in vals),
            flush=True,
        )
m.INPUT = "local"
m.D = Path(sys.argv[2])
assert m.CFG == v["config"]
assert m.stage() == m.get(r / "audit.json")["files"]
mat = m.table(m.usable("mind", "dev"), m.catalog("mind", "dev"), True)
assert all(
    rec["info"]["eval_signature"] == mat["sig"]
    for rec in records
    if rec["key"][0] == "mind"
)
ptr, y, tie, u = (mat[k] for k in ("ptr", "y", "tie", "u"))
disc = 1 / np.log2(np.arange(2, 7))


def metric(b, s, t):
    z = np.load(r / "jobs" / f"mind_{b}_{s}_xgb_F0_{t}.npy")

    def one(a, i):
        yy = y[a:i]
        order = np.lexsort((tie[a:i], -z[a:i]))[:5]
        return (yy[order] * disc[: len(order)]).sum() / disc[: int(yy.sum())].sum()

    return np.array([one(a, i) for a, i in zip(ptr, ptr[1:])])


def gap(b, s):
    return metric(b, s, "rank") - metric(b, s, "cls")


x = gap(100, None) - np.mean([gap(10, s) for s in range(42, 47)], axis=0)
_, ix = np.unique(u, return_inverse=True)
sn = np.bincount(ix, weights=x)
n = np.bincount(ix)
rng = np.random.default_rng(20261211)
z = []
for _ in range(10000):
    i = rng.integers(0, len(n), len(n))
    z.append(sn[i].sum() / n[i].sum())
a = [x.mean(), *np.quantile(z, [0.025, 0.975])]
print("recalculated", a)
b = json.loads((p / "primary_bootstrap.json").read_text())
assert np.allclose(a, [b[k] for k in ["C", "lower", "upper"]], rtol=0, atol=1e-12)
