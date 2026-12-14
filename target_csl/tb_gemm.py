"""Host packing for TB-21 through TB-23. Each PE owns one output tile."""
import numpy as np


def run_gemm(case, weight, bm, bn):
    m, n, k = (case.p[key] for key in ("M", "N", "K"))
    h, w = (m + bm - 1) // bm, (n + bn - 1) // bn
    # A and C columns are contiguous for the PE's vector multiply-add.
    a = np.pad(case.inputs["a"], ((0, h * bm - m), (0, 0)))
    b = np.pad(case.inputs[weight], ((0, 0), (0, w * bn - n)))
    inputs = {"a": np.repeat(a.reshape(h, bm, k).transpose(0, 2, 1)[:, None], w, axis=1),
              "b": np.tile(b.reshape(len(b), w, bn).transpose(1, 0, 2), (h, 1, 1))}

    def unpack(buf):
        tiles = buf.reshape(h, w, bn, bm)
        return tiles.transpose(0, 3, 1, 2).reshape(h * bm, w * bn)

    case.run(w, inputs, {"c": ("c", bm * bn)}, height=h, row_stride=w * bn,
             unpack=unpack, int16_inputs=("b",) if b.dtype.kind == "i" else ())
