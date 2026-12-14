"""Shared test harness for every source op.

Each op's test.py gives: CASES (name -> kernel params), make_inputs, reference, launch.
For each case this runs the Triton kernel, checks it against the reference, and writes
  data/<case>/inputs.npz    kernel inputs, keyed by argument name
  data/<case>/expected.npz  reference outputs, keyed by output name
  data/<case>/meta.json     params + tolerances
The CSL side (target_csl/csl_harness.py) reads these same files, so "correct" means
the same thing on GPU/interpreter and on the WSE simulator.
"""
import json
import os

import numpy as np


def run_cases(op_dir, cases, make_inputs, reference, launch, atol, rtol, seed=0, ref_params=()):
    """ref_params: names of case params the reference also needs (e.g. "eps"), passed by keyword."""
    failed = []
    for name, params in cases.items():
        rng = np.random.default_rng(seed)
        inputs = make_inputs(rng, **params)
        expected = reference(**inputs, **{k: params[k] for k in ref_params})
        got = launch(inputs, **params)
        try:
            for k in expected:
                np.testing.assert_allclose(got[k], expected[k], atol=atol, rtol=rtol)
            status = "PASS"
        except AssertionError as e:
            status, _ = "FAIL", failed.append(name)
            print(e)
        out = os.path.join(op_dir, "data", name)
        os.makedirs(out, exist_ok=True)
        np.savez(os.path.join(out, "inputs.npz"), **inputs)
        np.savez(os.path.join(out, "expected.npz"), **expected)
        with open(os.path.join(out, "meta.json"), "w") as f:
            json.dump({"params": params, "atol": atol, "rtol": rtol, "seed": seed}, f, indent=2)
        print(f"{status}  {name:8s} {params}")
    if failed:
        raise SystemExit(f"failed cases: {failed}")
