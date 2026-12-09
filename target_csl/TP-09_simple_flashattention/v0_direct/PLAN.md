# TP-09 v0_direct: Yinqi's plan (pseudocode written before the CSL, kept as written)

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

In this case, I assume, N0 is the total length

For the layout 
H = (N0)/B0 and take the upper limit 
W = (N0)/B0 and take the upper limit

So each PE represent one B0 * B0 tiles.

Therefore, for the whole PE grid to run, we need to have k[B0,] passing downward; and the Q[B0,] passing to the right. This is only part of the color information 

Inside for the information, m,s, and acc is also passing to the right, along the row. m is running max, s is the running sum, and acc is the running Σ p * v

For the information passing downward, I think corresponding k[B0,] is enough. 

For both moving downward and moving to the right, the edge information should be passed, so the masking is done in every PE, so the right most out of the bound part could be handled correctly, floar("inf") For that to happen, I believe each PE should also know where itself is located. 

So only the first row and first col receieve the corresponding input from host, then the data is flowing between PE. 

Row should also pass through corresponding V[B0] information. 

for location information about PE, both to the right and to downward need a location index, moving to the right make x + 1 and moving downward make 
```

## pe_program.csl plan
```
@triton.jit
def flashatt_kernel(q_ptr, k_ptr, v_ptr, z_ptr, N0, T, B0: tl.constexpr):

    corresponding q, either pointer or whole vector should be given to you. 

    for masking, qi should use the location index to check if it is out of scale. if location_y * B0 > N0 portion should be mask for q

    q = tl.load(q_ptr+qi, qi<N0, 0.0)  this is the old load

    m = tl.full([B0],float("-inf"),tl.float32) # running max
    s = tl.zeros([B0],dtype = tl.float32) # running sum
    acc = tl.zeros([B0],dtype = tl.float32) # running Σ p * v

    m,s,acc would be carried around to the right.

    Check PE should compute their own m,s,acc
    for t in range(0,T,B0):
        kj = t + tl.arange(0,B0)   # keys j same here, the keys should be already given. 

        mask_kj = kj<T just need to check for index 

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

    There is one more loop. 
      Once the previous information, from left about, m, s,acc, arrive, compare these two m, and update the two s, s with larger m should be kept while the smaller one times alpha to a complete new s. (This is correct right)

      So using similar way update the m and acc. 


    There is one loop, if it is the right most PE
      this tl store only apply to the right most PE: 
       tl.store(z_ptr+qi, acc/s, qi<N0)


    return
    
    Each PE should done something similar to this, but here are some difference. 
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

please write corresponding input based on the layout and pe_program. 
```
