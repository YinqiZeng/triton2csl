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
- `test.py` uses the Triton CPU interpreter by default. Set `TRITON_INTERPRET=0` to run on a GPU
  (not tried yet for the `TB-xx` ops).
- `run_all.sh [filter]` runs every `test.py`, or only the IDs that contain the filter.

## Upstream

| IDs | Upstream | Commit | License |
|---|---|---|---|
| `TP-xx` | [srush/Triton-Puzzles](https://github.com/srush/Triton-Puzzles) | `4d794ab` | Apache-2.0 (`../licenses/LICENSE.Triton-Puzzles`) |
| `TB-xx` | [meta-pytorch/tritonbench](https://github.com/meta-pytorch/tritonbench/tree/main/tritonbench/operators) | `8ecb9aa` | BSD-3-Clause (`../licenses/LICENSE.tritonbench`) |
| TB-04, 05, 06, 07, 12, 14 | [linkedin/Liger-Kernel](https://github.com/linkedin/Liger-Kernel), called by TritonBench | `0669dc3` | BSD-2-Clause (`../licenses/LICENSE.Liger-Kernel`) |

## Adding a TritonBench operator

`../CATALOG.md` lists what is left. Upstream, each operator is a folder like `operators/softmax/`. Its `operator.py`
registers several backends (Triton, PyTorch eager, sometimes Liger or `torch.compile`) and a `get_input_iter()` that
sets the input shapes. The Triton kernel is in the same folder, in `tritonbench/kernels/`, or in another package.
For `TB-xx_<name>/`:

1. `kernel.py`: one Triton kernel, forward pass only, with its helpers copied in and `@triton.autotune` removed.
2. `reference.py`: the same op in PyTorch, usually the eager backend from `operator.py`.
3. `test.py`: a few small fp32 cases through `harness.py`, including sizes that do not divide evenly. Call the kernel
   directly, not through upstream's wrapper: some wrappers fall back to PyTorch when there is no suitable GPU, and the
   test would then compare PyTorch with itself.
4. `UPSTREAM.md`: upstream file, commit, license, and every change you made.
5. An entry in `../ops.yaml`, and the row in `../CATALOG.md` moved to "Added".

If the reference needs a parameter that is not an array (`eps`, a causal flag), name it in `run_cases(..., ref_params=...)`.

The CPU interpreter cannot compute bf16 correctly, and cannot call the GPU math library (`libdevice`: `tanh`, `rsqrt`, ...).
Use fp32 and `tl.*` functions instead, and note it in `UPSTREAM.md`.
