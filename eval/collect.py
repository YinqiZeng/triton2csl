"""Gather pass/fail and simulator cycles for every op/version/case into results/summary.csv.

sim_cycles is the last cycle stamp in sim.log: the whole simulated run, including memcpy
in and out, not just the kernel. Add in-kernel timing (<time> module) for kernel-only numbers.
"""
import csv
import glob
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = []
for out in sorted(glob.glob(os.path.join(ROOT, "target_csl", "*", "v*", "out_*"))):
    vdir = os.path.dirname(out)
    op, version, case = os.path.basename(os.path.dirname(vdir)), os.path.basename(vdir), os.path.basename(out)[4:]
    log = os.path.join(out, "run.log")
    status = "PASS" if os.path.exists(log) and "SUCCESS" in open(log).read() else "FAIL"
    cycles = ""
    sim = os.path.join(out, "sim.log")
    if os.path.exists(sim):
        stamps = re.findall(r"^@(\d+)", open(sim).read(), re.M)
        cycles = max(map(int, stamps)) if stamps else ""
    rows.append({"op": op, "version": version, "case": case, "status": status, "sim_cycles": cycles})

os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
path = os.path.join(ROOT, "results", "summary.csv")
with open(path, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["op", "version", "case", "status", "sim_cycles"])
    w.writeheader()
    w.writerows(rows)
print(f"\n{len(rows)} runs, {sum(r['status'] == 'PASS' for r in rows)} passed -> {os.path.relpath(path, ROOT)}")
