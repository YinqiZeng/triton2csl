# TP-09 v0_direct: Yinqi's plan, refined (grammar and factual fixes to PLAN.md; PLAN.md is the original)

## layout.csl plan
```
param N0: i16;
param T:  i16;
param B0: i16;

// based on the p09 simple flash attention. 
// def flashatt_spec(q: Float32[Tensor, "200"], k: Float32[Tensor, "200"], v: Float32[Tensor, "200"]) -> Float32[Tensor, "200"]:
//     x = q[:, None] * k[None, :]
//     x_max = x.max(1, keepdim=True)[0]
//     x = x - x_max
//     x_exp = x.exp()
//     soft =  x_exp  / x_exp.sum(1, keepdim=True)
//     return (v[None, :] * soft).sum(1)

def flashatt_kernel(q_ptr, k_ptr, v_ptr, z_ptr, N0, T, B0: tl.constexpr):

In this case, I assume N0 is the total query length and T is the total key length.

For the layout:
H = N0/B0, rounded up (rows: query blocks)
W = T/B0, rounded up (columns: key blocks)

So each PE represents one B0 * B0 tile.

Therefore, for the whole PE grid to run, we need to have k[B0,] passing downward, and q[B0,] passing to the right. This is only part of the color information.

In addition, m, s, and acc are also passed to the right, along the row. m is the running max, s is the running sum, and acc is the running Σ p * v.

For the information passing downward, the corresponding k[B0,] and v[B0,] are enough.

For both moving downward and moving to the right, the edge information should be known, so the masking is done in every PE and the rightmost out-of-bound part is handled correctly (set to float("-inf")). For that to happen, each PE should also know where it is located.

So only the first row and first column receive the corresponding input from the host; then the data flows between PEs.

Each column should also pass down the corresponding v[B0] (v[j] belongs to key j, so it travels with k).

For location information about each PE, both directions need a location index: moving to the right makes x + 1 and moving downward makes y + 1.
(In the CSL, each PE gets its px, py at compile time from layout.csl, so the index does not need to be sent.)
```

## pe_program.csl plan
```
@triton.jit
def flashatt_kernel(q_ptr, k_ptr, v_ptr, z_ptr, N0, T, B0: tl.constexpr):

    The corresponding q, either a pointer or the whole vector, should be given to you.

    For masking, qi should use the location index to check if it is out of range: rows with py * B0 + i >= N0 should be masked for q.

    q = tl.load(q_ptr+qi, qi<N0, 0.0)  this is the old load

    m = tl.full([B0],float("-inf"),tl.float32) # running max
    s = tl.zeros([B0],dtype = tl.float32) # running sum
    acc = tl.zeros([B0],dtype = tl.float32) # running Σ p * v

    m, s, acc are carried to the right.

    Each PE should compute its own m, s, acc (one key block per PE, so this loop runs once):
    for t in range(0,T,B0):
        kj = t + tl.arange(0,B0)   # keys j: same here, the keys should already be given.

        mask_kj = kj<T   just need to check the index

        k = tl.load(k_ptr+kj, mask_kj, float(0.0))
        v = tl.load(v_ptr+kj, mask_kj, float(0.0))

        x = q[:,None] * k[None,:]
        x = tl.where(mask_kj[None,:], x, float("-inf"))

        m_new = tl.maximum(m,tl.max(x,axis=1))
        alpha = tl.exp(m-m_new)
        p = tl.exp(x - m_new[:,None])
        s = s*alpha + tl.sum(p,axis=1)
        acc = acc * alpha + tl.sum(p * v[None,:], axis=1)
        m = m_new

    There is one more step (skipped in the leftmost column, which has nothing to merge).
      Once the previous m, s, acc arrive from the left, compare the two m values and combine the two s values: the s with the larger m is kept as is, while the other is multiplied by alpha = exp(m_smaller - m_larger), and the two are added into a new s. (Confirmed correct.)

      Update acc the same way, and the new m is the larger of the two.


    There is one branch, if it is the rightmost PE:
      this tl.store only applies to the rightmost PE:
       tl.store(z_ptr+qi, acc/s, qi<N0)


    return
    
    Each PE should do something similar to this, with the differences noted above.
```

## run.py plan
```
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from csl_harness import load_case, compile_params, check_params, check  # pylint: disable=wrong-import-position

from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType, MemcpyOrder  # pylint: disable=no-name-in-module,wrong-import-position

Please write the corresponding input based on the layout and pe_program.
```
