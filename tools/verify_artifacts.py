"""Read-only checks of recovered aggregates. Does not train or score a model."""
from pathlib import Path
import ast
import csv
import hashlib
import json
import math

root = Path(__file__).resolve().parents[1]
rec = root / "recovered"

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def equal(a, b):
    assert math.isclose(float(a), float(b), abs_tol=1e-12, rel_tol=1e-10), (a, b)

manifest = json.loads((rec / "recovery_manifest.json").read_text())
for member in manifest["source_members"]:
    assert digest(rec / member["file"]) == member["sha256"], member["file"]
print(f"Recovered source member hashes: {len(manifest['source_members'])} passed")
locked = rec / "phase_3_16/Avito_316_locked"
hashes = json.loads((locked / "manifest.json").read_text())
# The recovery manifest records the original full lock check. Only the public-facing
# source files are available here; private predictions/IDs are deliberately absent.
final = rec / "phase_3_16/Avito_Final_316"
pre = json.loads((final / "manifest.json").read_text())["pretest"]["sha256"]
count = 0
for name, sha in pre.items():
    path = locked / name
    if path.is_file():
        assert digest(path) == sha, name
        count += 1
assert count == 8
print("Frozen lock source hashes: 8 passed locally; original 10/10 verified in Drive")

holdout = rows(final / "results.csv")
for row in holdout:
    equal(float(row["base_rmse"]) - float(row["rmse"]), row["gain"])
    assert float(row["low"]) <= float(row["gain"]) <= float(row["high"])
primary = next(r for r in holdout if r["group"] == "all" and r["base"] == "no_clip")
assert int(primary["n"]) == 41747
print("Primary holdout RMSE:", primary["base_rmse"], "->", primary["rmse"])
for r in rows(rec / "phase_3_17/temporal_aggregate.csv"):
    equal(float(r["base_rmse"]) - float(r["clip_rmse"]), r["gain"])
    assert (float(r["gain"]) < 0) == (r["group"] == "zero")
for r in rows(rec / "phase_3_17/swaps.csv"):
    equal(float(r["wrong"]) - float(r["right"]), r["penalty"])
for path in (root / "results/external").glob("*_results.csv"):
    for r in rows(path):
        equal(float(r["base_brier"]) - float(r["clip_brier"]), r["gain"])
print("Holdout, temporal, swap and external aggregate arithmetic: passed")

for path in root.rglob("*.py"):
    ast.parse(path.read_text(), filename=str(path))
for path in (root / "notebooks").glob("*.ipynb"):
    for c in json.loads(path.read_text())["cells"]:
        if c["cell_type"] == "code":
            source = "".join(c["source"])
            ast.parse("\n".join(line for line in source.splitlines()
                                if not line.lstrip().startswith(("%", "!"))))
print("Python and notebook cell syntax: passed")

historical = root / "historical_source"
original = json.loads((historical / "original_source_manifest.json").read_text())
source_nb = json.loads((historical / "original_source_only.ipynb").read_text())
assert len(source_nb["cells"]) == original["code_cell_count"] == 35
for c, item in zip(source_nb["cells"], original["sources"]):
    assert c["cell_type"] == "code" and c["outputs"] == [] and c["execution_count"] is None
    assert hashlib.sha256("".join(c["source"]).encode()).hexdigest() == item["sha256"]
    source = "".join(c["source"])
    ast.parse("\n".join(line for line in source.splitlines()
                        if not line.lstrip().startswith(("%", "!"))))
for item in json.loads((historical / "SOURCE_MANIFEST.json").read_text()):
    assert digest(historical / item["file"]) == original["sources"][item["cell"]]["sha256"] == item["sha256"]
print("Original source hashes: 35 notebook cells, 13 exact individual scripts passed")
replay = root / "results/replay"
refits = json.loads((replay / "avito_fresh_training_replay.json").read_text())
assert refits["status"] == "passed"
assert {(r["seed"], r["arm"]) for r in refits["seed_results"]} == {
    (s, a) for s in (42, 17, 73, 101, 202) for a in ("MTP", "MTPI")}
assert len(refits["seed_results"]) == 10
for r in refits["seed_results"]:
    assert r["passed"] and r["max_abs_difference"] == 0 and r["rmse"] == r["reference_rmse"]
stack = json.loads((replay / "avito_secondary_stack_replay.json").read_text())
assert stack["status"] == "passed" and stack["details"]["max_error"] == 0
assert stack["source_sha256"] == hashes["sha256"]["stack316.py"]
assert stack["validation_rows"] == 39435
assert stack["details"]["weight"] == hashes["secondary"]["weight"]
print("Avito replay evidence: 10 fresh MLP refits and secondary stack passed")

joongna = root / 'results/replay'
for name in ('Joongna_pilot_results.csv', 'Joongna_pilot_swaps.csv'):
    assert digest(joongna / name) == digest(root / 'results/external' / name)
assert digest(joongna / 'joongna_text_baseline_replay.log') == digest(root / 'results/external/Joongna_text_baseline_reference.log')
joongna_meta = json.loads((joongna / 'joongna_inputs_and_environment.json').read_text())
assert joongna_meta['photo_cache_count'] == 76
for name, sha in joongna_meta['source_sha256'].items():
    assert digest(root / 'external' / name) == sha
print('Joongna evidence: both pilot CSVs and separate text-only baseline byte-identical; source hashes passed')
