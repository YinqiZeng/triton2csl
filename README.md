# triton2csl

Translating Triton kernels to CSL for the Cerebras Wafer-Scale Engine (WSE), with humans and AI working together.

The source ops come from two repos:
- **Triton-Puzzles** ([srush/Triton-Puzzles](https://github.com/srush/Triton-Puzzles))
- **TritonBench operators** ([meta-pytorch/tritonbench](https://github.com/meta-pytorch/tritonbench/tree/main/tritonbench/operators))

Together they give up to ~60 ops. Each op has a Triton version in `source_triton/` and one or more CSL
versions in `target_csl/`. Both are checked against the same input and expected-output files.

## Layout

```
triton2csl/
├── ops.yaml          one entry per op: source, upstream commit, level, status, owner
├── source_triton/    Triton side: harness.py + one folder per op
│   └── <ID>/         kernel, reference, tests, shared test data
├── target_csl/       CSL side: csl_harness.py + one folder per op
│   └── <ID>/         CSL versions (v0, v1, ...) + NOTES.md
├── eval/             run_op.sh (shared runner) + one folder per op
│   └── <ID>/         run.sh, results.csv, REPORT.md (latest result per version x case)
├── results/          summary.csv: all ops' results.csv joined (rebuilt, never rerun)
├── LICENSE           this repo (Apache-2.0)
└── licenses/         licenses of the upstream code
```

CSL versions:
- `v0`: a working CSL version that **directly mirrors the Triton kernel's tiling**: the Triton grid,
  loop and blocks map one-to-one onto the PE grid. It is correct on every test case, but not tuned.
  "Direct" describes the design, not who wrote it. Who did what is recorded per op (`owner` in
  `ops.yaml`, "Who did what" in `NOTES.md`).
- `v1`, ...: later versions that change the design or the per-PE code for speed, each with its
  change and cycle counts logged in `NOTES.md`.

IDs: `TP-xx` for a Triton-Puzzles puzzle (`TP-xx-yy` when one task covers puzzles xx to yy), `TB-xx` for TritonBench ops.

## How a pair is tested

1. `python source_triton/<ID>/test.py` runs the Triton kernel on each test case, checks it
   against `reference.py`, and writes `data/<case>/{inputs.npz, expected.npz, meta.json}`.
   These files are committed, so the CSL side can run without a Triton environment.
2. `target_csl/<ID>/v*/commands.sh <case> [wse2|wse3]` compiles the CSL with the case's parameters,
   runs it on the simulator, and checks the output against the same `expected.npz`.
3. `eval/<ID>/run.sh` does step 2 for every version and case of that op only (narrow it with
   `-v <version>` / `-c <case>`, pick the chip with `-a wse2`, add `--triton` to redo step 1 first).
   It updates that op's `eval/<ID>/results.csv` and `REPORT.md`; rows it did not run are kept.
   Logs and compile output go to `eval/<ID>/runs/<version>/<case>/` (not committed).
   A new op gets its eval folder with `eval/new_op.sh <ID>`.

## Setup

- Triton side: `source ~/Home/Triton/env.sh` (Python 3.12, torch 2.15, triton 3.9). Without a GPU the
  tests run in the Triton CPU interpreter (`TRITON_INTERPRET=1`, the default in `test.py`).
- CSL side: Cerebras SDK 2.10.1 (`cslc` and `cs_python` on `PATH`).
  `cs_python` runs in a container that only mounts the current directory, so `commands.sh` calls
  it from the repo root.

## Quick start

```bash
source ~/Home/Triton/env.sh
python source_triton/TP-01-02_constant_add/test.py     # Triton: all cases
target_csl/TP-01-02_constant_add/v0/commands.sh p02     # CSL: one case on the simulator
eval/TP-01-02_constant_add/run.sh                       # eval this op: all versions, all cases
eval/TP-01-02_constant_add/run.sh -v v0 -c p02   # eval this op: one version, one case
eval/run_all.sh                                         # eval every op (each op's run.sh in turn)
```

## License

This repo is licensed under Apache-2.0 (`LICENSE`). It includes code adapted from:

| From | License | File |
|---|---|---|
| [srush/Triton-Puzzles](https://github.com/srush/Triton-Puzzles) (Triton kernels, `TP-*`) | Apache-2.0 | `licenses/LICENSE.Triton-Puzzles` |
| [meta-pytorch/tritonbench](https://github.com/meta-pytorch/tritonbench) (Triton kernels, `TB-*`) | BSD-3-Clause | `licenses/LICENSE.tritonbench` |
| [Cerebras sdk-examples](https://github.com/Cerebras/sdk-examples) v2.10.0 (CSL templates) | Apache-2.0 | `licenses/LICENSE.cerebras-sdk-examples` |

Files adapted from these keep the original copyright header and say what was changed.
