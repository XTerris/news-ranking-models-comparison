"""Verify the public design and aggregates without private datasets or model fitting."""

import csv
import hashlib
import itertools
import json
from math import isclose

from materialize import HERE, RESULTS


def require(ok, label):
    if not ok:
        raise ValueError(label)


def close(x, y):
    require(isclose(float(x), float(y), abs_tol=1e-12, rel_tol=0), (x, y))


def load(name):
    return json.loads((RESULTS / name).read_bytes())


def table(name, keys):
    with (RESULTS / (name + ".csv")).open(encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    data = {tuple(r[k] for k in keys): r for r in rows}
    require(len(data) == len(rows), "duplicate " + name)
    return data


def check():
    config = json.loads((HERE.parent / "config.json").read_bytes())["protocol"]
    config_hash = hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    )
    prov = load("provenance.json")
    require(config_hash.hexdigest() == prov["public_payload_sha256"]["protocol"], "config")
    for path, ref in [
        (HERE / "v3.py.in", "public_template_sha256"),
        (RESULTS / "manifest.public.json", "public_manifest_sha256"),
    ]:
        require(hashlib.sha256(path.read_bytes()).hexdigest() == prov[ref], ref)
    jobs = load("manifest.public.json")
    variants = list(itertools.product(("xgb", "cat"), ("F0", "F1"), ("cls", "rank")))
    budgets = [(p, s) for s in range(42, 47) for p in (10, 25, 50, 75)] + [
        (100, "full")
    ]
    plan = [(d, p, s, *v) for d in ("mind", "eb") for p, s in budgets for v in variants]
    require(len(jobs) == len(set(plan)) == 336, "grid size")
    sizes = {}
    for job, expected in zip(jobs, plan, strict=True):
        k = tuple(
            job[x]
            for x in ("dataset", "budget", "sample_seed", "library", "features", "role")
        )
        require(k == expected and job["status"] == "complete", k)
        require(job["params_ref"] == k[3] + "." + k[5], "parameters")
        size = job["groups"], job["candidates"]
        require(sizes.setdefault(k[:3], size) == size, "sample size")
    summary = load("audit.summary.json")
    require(summary["overlap"] == {"mind": 73152, "eb": 0}, "split IDs")
    require(
        len(summary["splits"]) == 4
        and {a["dataset"] + "/" + a["split"] for a in summary["splits"]}
        == set(config["counts"]),
        "splits",
    )
    for x in summary["splits"]:
        excluded = int((x["dataset"], x["split"]) == ("mind", "train"))
        require(x["excluded"] == x["same_event_reordered"] == excluded, "exclusions")
        require(
            x["extra_click_entries"] == x["repeated_click_impressions"], "repeat counts"
        )
        if x["split"] == "train":
            require(
                sizes[x["dataset"], 100, "full"] == (x["eligible"], x["candidates"]),
                "full train",
            )
        fields = (
            "raw",
            "eligible",
            "candidates",
            "clicks",
            "repeated_click_impressions",
        )
        require(
            [x[f] for f in fields] == config["counts"][x["dataset"] + "/" + x["split"]],
            "audit",
        )
    keys = ["dataset", "library", "features"]
    curves = table("curves", keys + ["budget"])
    contrasts = table("contrasts", keys)
    seeds = table("seed_contrasts", keys + ["seed"])
    require((len(curves), len(contrasts), len(seeds)) == (40, 8, 40), "tables")
    primary = ("mind", "xgb", "F0")
    for k in itertools.product(("mind", "eb"), ("xgb", "cat"), ("F0", "F1")):
        row = contrasts[k]
        require(row["primary"] == str(k == primary), "primary")
        for p in ("10", "25", "50", "75", "100"):
            a = curves[k + (p,)]
            close(a["gap"], float(a["rank"]) - float(a["cls"]))
            require(int(a["repeats"]) == (1 if p == "100" else 5), "repeats")
        lo, hi = (curves[k + (p,)] for p in ("10", "100"))
        close(row["gap10"], lo["gap"])
        close(row["gap100"], hi["gap"])
        close(row["C"], float(hi["gap"]) - float(lo["gap"]))
        values = [float(seeds[k + (str(s),)]["C_s"]) for s in range(42, 47)]
        close(row["C"], sum(values) / 5)
        for role in ("rank", "cls"):
            close(row["G_" + role], float(hi[role]) - float(lo[role]))
        close(row["C"], float(row["G_rank"]) - float(row["G_cls"]))
    b = load("primary_bootstrap.json")
    close(b["C"], contrasts[primary]["C"])
    close(b["C"], 0.0023475853997671006)
    close(b["lower"], 0.0012657606977612007)
    close(b["upper"], 0.003413789934110649)
    require((b["seed"], b["users"], b["reps"]) == (20261211, 50000, 10000), "bootstrap")
    print(
        "OK: 336 jobs, 168 pairs, 42 samples, 40 points, 8 contrasts, 40 seed contrasts"
    )


if __name__ == "__main__":
    check()
