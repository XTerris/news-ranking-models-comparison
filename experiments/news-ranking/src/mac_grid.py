"""Portable Mac entry point. The data-dependent engine is built by materialize.py."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import argparse
import fcntl
import os
import time
import numpy as np
import v3 as m
from materialize import RESULTS
import json


def prepare(d):
    t, v = m.matrices(d)
    for split, matrix in [("t", t), ("v", v)]:
        path = cache / d / split
        for key, array in matrix.items():
            if array is not None and key != "sig":
                m.publish(path / (key + ".npy"), m.npbytes(array))
        m.put(path / "sig.json", matrix["sig"])


def load(d):
    def read(split):
        p = cache / d / split
        result = {
            a.stem: np.load(a, allow_pickle=False, mmap_mode="r")
            for a in p.glob("*.npy")
        }
        result["sig"] = m.get(p / "sig.json")
        return result

    return read("t"), read("v")


def init(d, folder, expected):
    global local, cache, token, t, v
    local = folder
    cache = local / "cache"
    token = expected
    t, v = load(d)


def train(pair):
    k, idx = pair
    info = m.info_for(t, v, idx)
    n = m.name(k)
    print("START", n, time.ctime(), flush=True)
    tr = m.select(t, idx)
    rec = m.commit(local / "jobs", k, token, info, tr, v)
    print(
        "COMMIT", n, rec["sha256"], round(rec["seconds"], 2), time.ctime(), flush=True
    )
    return n


def run(d):
    local.mkdir(parents=True, exist_ok=True)
    assert m.stage() == audit["files"]
    m.put(local / "protocol.json", m.CONFIG)
    m.put(local / "audit.json", audit)
    m.JOB = local / "jobs"
    done = m.scan(True)
    assert all(x["host"]["platform"].startswith("macOS") for x in done.values())
    t, v = load(d)
    tasks = []
    for p, s, idx in m.budgets(t):
        info = m.info_for(t, v, idx)
        filename = f"{d}-{p}-{s}"
        for library, f, r in m.VAR:
            k = (d, p, s, library, f, r)
            if k in done:
                assert done[k]["info"] == info
                continue
            if (local / "jobs" / (m.name(k) + ".npy")).exists():
                raise RuntimeError("orphan " + m.name(k))
            tasks.append((k, idx))
        if any(k[:3] == (d, p, s) for k, _ in tasks):
            m.publish(local / "samples" / (filename + ".npy"), m.npbytes(t["q"][idx]))
            m.put(local / "samples" / (filename + ".json"), info)
    print("TASKS", len(tasks), d, flush=True)
    tasks.sort(
        key=lambda it: (it[0][1] if it[0][3] == "cat" and it[0][5] == "rank" else 0),
        reverse=True,
    )
    with ProcessPoolExecutor(
        max_workers=2,
        mp_context=get_context("spawn"),
        initializer=init,
        initargs=(d, local, token),
    ) as pool:
        queue = []
        for task in tasks:
            if len(queue) == 2:
                future = next(as_completed(queue))
                queue.remove(future)
                future.result()
            if (local / "pause").exists():
                break
            queue.append(pool.submit(train, task))
        for f in queue:
            f.result()
    print("FINISHED", d, len(m.scan(True)), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["audit", "train", "verify", "analyze"])
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--approve-audit")
    args = parser.parse_args()
    os.umask(0o077)
    m.D = args.data.resolve()
    local = m.ROOT = args.output.resolve()
    local.mkdir(parents=True, exist_ok=True)
    lock = (local / "writer.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    cache = local / "cache"
    m.JOB = local / "jobs"
    m.INPUT = "local"
    refs = json.loads((RESULTS / "provenance.json").read_text())["public_payload_sha256"]
    m.ck(m.CFG == refs["protocol"], "version or protocol mismatch")
    if args.mode == "audit":
        m.audit(m.stage())
        m.put(local / "protocol.json", m.CONFIG)
    else:
        m.ck(m.get(local / "protocol.json") == m.CONFIG, "protocol")
        audit = m.get(local / "audit.json")
        token = m.APPROVED_AUDIT = m.dig(audit)
        m.ck(token == refs["audit"] and m.stage() == audit["files"], "snapshot")
        if args.mode == "train":
            m.ck(token == args.approve_audit, "review audit before training")
            for dataset in m.SETS:
                if (local / "pause").exists():
                    break
                prepare(dataset)
                run(dataset)
        else:
            m.MODE = args.mode
            m.finish(audit)
