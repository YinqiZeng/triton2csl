"""Update one pair's eval/<ID>/results.csv and REPORT.md from its runs, then rebuild results/summary.csv.

Usage: python3 eval/collect.py <ID> [version/case ...]
  With version/case arguments, only those rows are updated (the latest run replaces the old row).
  Without them, every run folder in eval/<ID>/runs/ is read. Rows with no run folder are kept, so
  results.csv (committed) survives a fresh clone where runs/ (gitignored) is empty.

results/summary.csv is the concatenation of every eval/*/results.csv; nothing is rerun to build it.

sim_cycles is the last cycle stamp in sim.log: the whole simulated run, including memcpy in and out,
not just the kernel. Add in-kernel timing (<time> module) for kernel-only numbers.
"""
import csv
import glob
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIELDS = ["version", "case", "arch", "status", "sim_cycles", "date"]


def read_run(run_dir):
    version, case = run_dir.rstrip("/").split(os.sep)[-2:]
    row = {"version": version, "case": case, "arch": "", "status": "FAIL", "sim_cycles": "", "date": ""}
    meta = os.path.join(run_dir, "run.json")
    if os.path.exists(meta):
        m = json.load(open(meta))
        row["arch"], row["date"] = m.get("arch", ""), m.get("date", "")
        ok = m.get("exit", 1) == 0
    else:
        ok = True
    log = os.path.join(run_dir, "run.log")
    if not (ok and os.path.exists(log) and "SUCCESS" in open(log).read()):
        return row
    row["status"] = "PASS"
    sim = os.path.join(run_dir, "sim.log")
    if os.path.exists(sim):
        stamps = re.findall(r"^@(\d+)", open(sim).read(), re.M)
        row["sim_cycles"] = max(map(int, stamps)) if stamps else ""
    return row


def write_report(op, rows, path):
    n_pass = sum(r["status"] == "PASS" for r in rows)
    lines = [
        f"# {op}: evaluation",
        "",
        f"Triton source: [`source_triton/{op}`](../../source_triton/{op}) · "
        f"CSL: [`target_csl/{op}`](../../target_csl/{op}) · "
        f"design notes: [`NOTES.md`](../../target_csl/{op}/NOTES.md)",
        "",
        f"**{n_pass}/{len(rows)} pass.** Latest result per version and case "
        f"(rerun: `eval/{op}/run.sh`, or `eval/{op}/run.sh -v <version> -c <case>`).",
        "sim_cycles covers the whole simulated run, including memcpy in and out.",
        "",
        "| version | case | arch | status | sim_cycles | date |",
        "|---|---|---|---|--:|---|",
    ]
    lines += [f"| {r['version']} | {r['case']} | {r['arch']} | {r['status']} | {r['sim_cycles']} | {r['date']} |"
              for r in rows]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    op = sys.argv[1]
    ev = os.path.join(ROOT, "eval", op)
    runs = os.path.join(ev, "runs")
    targets = sys.argv[2:] or sorted(os.path.relpath(d, runs) for d in glob.glob(os.path.join(runs, "*", "*/")))

    path = os.path.join(ev, "results.csv")
    table = {}
    if os.path.exists(path):
        for r in csv.DictReader(open(path)):
            table[(r["version"], r["case"])] = r
    for t in targets:
        r = read_run(os.path.join(runs, t))
        table[(r["version"], r["case"])] = r
    rows = [table[k] for k in sorted(table)]

    os.makedirs(ev, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    write_report(op, rows, os.path.join(ev, "REPORT.md"))
    print(f"\n{op}: {sum(r['status'] == 'PASS' for r in rows)}/{len(rows)} pass "
          f"-> eval/{op}/results.csv, eval/{op}/REPORT.md")

    # results/summary.csv = all pairs, no rerun
    allrows = []
    for p in sorted(glob.glob(os.path.join(ROOT, "eval", "*", "results.csv"))):
        o = os.path.basename(os.path.dirname(p))
        allrows += [{"op": o, **r} for r in csv.DictReader(open(p))]
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["op"] + FIELDS)
        w.writeheader()
        w.writerows(allrows)


if __name__ == "__main__":
    main()
