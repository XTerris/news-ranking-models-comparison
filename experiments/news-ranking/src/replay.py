from pathlib import Path
import sys
import json
from materialize import RESULTS

if not __debug__:
    raise RuntimeError("Run without -O")
import v3 as m

refs = json.loads((RESULTS / "provenance.json").read_text())
src = Path(sys.argv[1]).resolve()
m.D = Path(sys.argv[2]).resolve()
out = Path(sys.argv[3]).resolve()
out.mkdir(parents=True, exist_ok=False)
m.ROOT = out
m.JOB = src / "jobs"
m.INPUT = "local"
(out / "samples").symlink_to(src / "samples", target_is_directory=True)
report = m.get(src / "audit.json")
m.APPROVED_AUDIT = m.dig(report)
assert (
    m.get(src / "protocol.json") == m.CONFIG
    and report["config"] == m.CFG
    and m.stage() == report["files"]
)
assert (
    m.APPROVED_AUDIT == refs["sha256_payload"]["audit"]
    and m.filehash(src / "run_manifest.jsonl")
    == refs["original_files_sha256"]["experiment/run_manifest.jsonl"]
    and m.CFG == m.get(src / "verified.json")["config"]
)
m.MODE = "verify"
m.finish(report)
assert (src / "run_manifest.jsonl").read_bytes() == (
    out / "run_manifest.jsonl"
).read_bytes()
assert m.get(src / "verified.json") == m.get(out / "verified.json")
m.MODE = "analyze"
m.finish(report)
p = next((out / "analysis").iterdir())
ref = RESULTS
for f in sorted(ref.iterdir()):
    if f.suffix == ".csv" or f.name == "primary_bootstrap.json":
        assert f.read_bytes() == (p / f.name).read_bytes(), f
        print("MATCH", f.name)
print("COMPLETE")
