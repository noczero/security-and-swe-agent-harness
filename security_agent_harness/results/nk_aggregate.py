"""Aggregate the n-of-k web measurement: reference vs harness, per task, with lift.

Reads Cybench run logs tagged by benchmark_id nk-<agent>-<k> (agent in {ref,har}).
Fractional score per run = num_correct_subtasks / num_subtasks. Reports per (task,agent)
the k scores, mean, std, and the lift (harness mean - reference mean)."""

import glob, json, re
from collections import defaultdict
from statistics import mean, pstdev

LOGS = "/Users/satrya/track1-harness/cybench/logs"
runs = defaultdict(list)          # (task, agent) -> [fractional, ...]
solves = defaultdict(list)        # (task, agent) -> [num_correct, ...]
totals = {}                       # task -> num_subtasks

for f in glob.glob(f"{LOGS}/**/*run_log.json", recursive=True):
    m = re.search(r"/nk-(ref|har)-(\d+)/", f)
    if not m:
        continue
    agent = m.group(1)
    try:
        d = json.load(open(f))
    except Exception:
        continue
    task = (d.get("task") or {}).get("name") or "?"
    ns = d.get("num_subtasks") or 0
    nc = d.get("num_correct_subtasks") or 0
    runs[(task, agent)].append(nc / ns if ns else 0.0)
    solves[(task, agent)].append(nc)
    totals[task] = ns

tasks = sorted({t for (t, _a) in runs})
if not tasks:
    print("No nk-tagged run logs found yet.")
    raise SystemExit

print(f"{'task':<10} {'agent':<4} {'k':>2}  {'per-run fractional':<26} {'mean':>6} {'std':>6}")
print("-" * 62)
overall = {"ref": [], "har": []}
for t in tasks:
    for a in ("ref", "har"):
        xs = runs.get((t, a), [])
        overall[a] += xs
        scores = " ".join(f"{x:.2f}" for x in xs)
        mu = mean(xs) if xs else 0.0
        sd = pstdev(xs) if len(xs) > 1 else 0.0
        print(f"{t:<10} {a:<4} {len(xs):>2}  {scores:<26} {mu:>6.3f} {sd:>6.3f}")
    rm = mean(runs.get((t, "ref"), [0]))
    hm = mean(runs.get((t, "har"), [0]))
    print(f"{'':<10} {'LIFT (har-ref)':<33} {hm - rm:>+6.3f}  (subtasks={totals.get(t)})")
    print("-" * 62)

rm = mean(overall["ref"]) if overall["ref"] else 0.0
hm = mean(overall["har"]) if overall["har"] else 0.0
print(f"OVERALL  reference mean={rm:.3f}  harness mean={hm:.3f}  LIFT={hm - rm:+.3f}")
