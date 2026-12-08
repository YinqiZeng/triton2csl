"""Shared host-side helpers for CSL run.py scripts (runs under cs_python).

Loads the case files written by source_triton/harness.py, so the CSL kernel is checked
against exactly the inputs and expected outputs the Triton kernel was checked against.
"""
import json
import os

import numpy as np


def load_case(case_dir):
    inputs = dict(np.load(os.path.join(case_dir, "inputs.npz")))
    expected = dict(np.load(os.path.join(case_dir, "expected.npz")))
    with open(os.path.join(case_dir, "meta.json")) as f:
        meta = json.load(f)
    return inputs, expected, meta


def compile_params(out_dir):
    with open(os.path.join(out_dir, "out.json")) as f:
        return {k: int(v) for k, v in json.load(f)["params"].items()}


def check_params(compiled, meta):
    for k, v in meta["params"].items():
        if k in compiled and compiled[k] != v:
            raise SystemExit(f"compiled {k}={compiled[k]} but case expects {k}={v}")


def check(got, expected, meta):
    for k in expected:
        np.testing.assert_allclose(got[k], expected[k], atol=meta["atol"], rtol=meta["rtol"])
