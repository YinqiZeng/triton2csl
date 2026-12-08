# source_triton

The Triton side of each op. Each `<ID>/` folder has:

| File | What it is |
|---|---|
| `kernel.py` | the Triton kernel, solved/working version |
| `reference.py` | plain NumPy/PyTorch version of the same op |
| `test.py` | test cases (kernel params + seeded inputs); runs the kernel through `harness.py`, checks it, writes `data/<case>/` |
| `data/<case>/` | `inputs.npz`, `expected.npz`, `meta.json`, shared with the CSL side |
| `UPSTREAM.md` | (TritonBench ops only) upstream file, commit, and what was changed |

Notes:
- Triton requires block sizes to be powers of 2 (`tl.arange`), so every test case uses one.
- `test.py` uses the Triton CPU interpreter by default. Set `TRITON_INTERPRET=0` to run on a GPU.

## Upstream

| IDs | Upstream | Commit | License |
|---|---|---|---|
| `TP-xx` | [srush/Triton-Puzzles](https://github.com/srush/Triton-Puzzles) | `4d794ab` | Apache-2.0 (`../licenses/LICENSE.Triton-Puzzles`) |
| `TB-xx` | [meta-pytorch/tritonbench](https://github.com/meta-pytorch/tritonbench/tree/main/tritonbench/operators) | `dd84454` | BSD-3-Clause (`../licenses/LICENSE.tritonbench`) |

## Adding a TritonBench operator

Upstream, each operator is a folder like `operators/softmax/operator.py`. That file registers several
backends (Triton, PyTorch eager, sometimes Liger or torch.compile) and a `get_input_iter()` that sets the
input shapes. Some Triton kernels are imported from elsewhere in the repo. For `TB-xx_<name>/`:

1. `kernel.py`: the Triton backend only, with any imported helper kernels copied in.
2. `reference.py`: the PyTorch eager baseline from `operator.py`.
3. `test.py`: a few fixed shapes from `get_input_iter()`, using `harness.py`.
4. `UPSTREAM.md`: upstream file path(s), commit, and every change you made.
5. An entry in `../ops.yaml`.
