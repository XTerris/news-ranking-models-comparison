from pathlib import Path
import v3 as m
import numpy as np
import sys
import hashlib

if not __debug__:
    raise RuntimeError("Run without -O")
mac, colab, data = map(Path, sys.argv[1:])
m.D = data
m.INPUT = "local"
audit = m.get(mac / "audit.json")
assert m.stage() == audit["files"] == m.get(colab / "audit.json")["files"]
assert m.CONFIG == m.get(colab / "protocol.json") == m.get(mac / "protocol.json")
m.APPROVED_AUDIT = m.dig(audit)
t, v = m.matrices("mind")
idx = next(x for p, s, x in m.budgets(t) if (p, s) == (10, 42))
info = m.info_for(t, v, idx)


def layout(split, matrix, indices):
    # Recreate the order bound to the recorded matrix signature.
    by_id = {q: (a, y) for q, u, ts, h, a, y in m.usable("mind", split)}
    ptr = matrix["ptr"]
    h = hashlib.sha256()
    canonical = hashlib.sha256()
    groups = {}
    for i in indices:
        q = int(matrix["q"][i])
        a, y = by_id[q]
        assert list(a) == sorted(set(a))
        sl = slice(ptr[i], ptr[i + 1])
        assert len(a) == matrix["size"][i]
        assert np.array_equal(matrix["y"][sl], [int(j in y) for j in a])
        row = (
            m.js(["mind", split, q, a, len(a)]).encode()
            + matrix["y"][sl].astype("<i4").tobytes()
            + matrix["X"][sl].astype("<f4").tobytes()
        )
        h.update(row)
        order = np.argsort(np.asarray(a), kind="stable")
        groups[q] = (
            m.js(["mind", split, q, tuple(a[j] for j in order), len(a)]).encode()
            + matrix["y"][sl][order].astype("<i4").tobytes()
            + matrix["X"][sl][order].astype("<f4").tobytes()
        )
    for q in sorted(groups):
        canonical.update(groups[q])
    assert canonical.digest() == h.digest()
    assert np.all(np.diff(matrix["q"][indices]) > 0)
    print(split, h.hexdigest(), canonical.hexdigest())
    return by_id


layout("train", t, idx)
lookup = layout("dev", v, np.arange(len(v["q"])))


# A lexicographic join on the full key, rather than a join on array offset.
# Both roots have the same checked eval signature, so keys can be reconstructed.
def keyed(scores):
    start = 0
    for q in v["q"]:
        articles = lookup[int(q)][0]
        for j, article in enumerate(articles):
            yield ("mind", "dev", int(q), article), scores[start + j]
        start += len(articles)
    assert start == len(scores)


def top(z):
    group = np.repeat(np.arange(len(v["size"])), v["size"])
    order = np.lexsort((v["tie"], -z, group))
    return np.array(
        [
            np.where(
                v["size"] > i, order[v["ptr"][:-1] + np.minimum(i, v["size"] - 1)], -1
            )
            for i in range(5)
        ]
    )


for library, f, r in [
    ("xgb", "F0", "cls"),
    ("xgb", "F0", "rank"),
    ("xgb", "F1", "rank"),
    ("cat", "F0", "cls"),
    ("cat", "F1", "rank"),
]:
    k = ("mind", 10, 42, library, f, r)
    scores = []
    for base in (colab, mac):
        assert m.get(base / "samples/mind-10-42.json") == info
        assert np.array_equal(
            np.load(base / "samples/mind-10-42.npy", allow_pickle=False), t["q"][idx]
        )
        rec, z = m.load_job(base / "jobs", k, m.APPROVED_AUDIT, True, info)
        if library == "xgb" and r == "rank":
            model = rec["actual"]["learner"]
            obj = model["objective"]["lambdarank_param"]
            assert (
                obj["lambdarank_pair_method"] == "mean"
                and int(obj["lambdarank_num_pair_per_sample"]) == 4
            )
            assert (
                int(model["generic_param"]["seed"]) == 42
                and int(model["generic_param"]["nthread"]) == 4
            )
        scores.append(z)

    def join():
        for (ka, a), (kb, b) in zip(keyed(scores[0]), keyed(scores[1]), strict=True):
            assert ka == kb
            yield a, b

    pairs = np.fromiter(join(), dtype=np.dtype((np.float64, 2)))
    a, b = pairs.T
    print(
        m.name(k),
        len(a),
        int(np.sum((top(a) != top(b)).any(axis=0))),
        np.max(abs(a - b)),
        np.mean(m.metric(v, b) - m.metric(v, a)),
    )
print("OK")
