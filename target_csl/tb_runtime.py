"""A rectangle of PEs, with one contiguous slice per PE in each host buffer."""
import argparse
import os

import numpy as np
from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType, MemcpyOrder
from csl_harness import check, check_params, compile_params, load_case


class Case:
    def __init__(self):
        parser = argparse.ArgumentParser()
        parser.add_argument("--name", required=True)
        parser.add_argument("--case-dir", required=True)
        parser.add_argument("--cmaddr")
        args = parser.parse_args()
        self.inputs, self.expected, self.meta = load_case(args.case_dir)
        self.p = self.meta["params"]
        check_params(compile_params(args.name), self.meta)
        # Keep simulator logs alongside the compiled program.
        os.chdir(args.name)
        self.runner = SdkRuntime(".", cmaddr=args.cmaddr, suppress_simfab_trace=True)

    def run(self, width, inputs, outputs, *, height=1, last_only=False, row_stride=None, unpack=None):
        """Transfer row-major tiles and check all requested device outputs.

        Outputs map expected keys to (device symbol, words per PE).
        last_only reads the eastern edge after a fabric reduction. An optional
        unpack function restores logical row order before padding checks.
        """
        runner = self.runner
        symbols = {name: runner.get_id(name) for name in
                   set(inputs) | {name for name, _ in outputs.values()}}
        options = dict(streaming=False, order=MemcpyOrder.ROW_MAJOR,
                       data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
        runner.load()
        runner.run()
        got = {}
        try:
            for name, values in inputs.items():
                buf = np.array(values, dtype=np.float32, order="C", copy=True).ravel()
                assert buf.size % (width * height) == 0
                runner.memcpy_h2d(symbols[name], buf, 0, 0, width, height, buf.size // (width * height), **options)
            runner.launch("compute", nonblock=False)
            count = 1 if last_only else width
            for key, (name, size) in outputs.items():
                buf = np.empty(count * height * size, np.float32)
                runner.memcpy_d2h(buf, symbols[name], width - count, 0, count, height, size, **options)
                if unpack is not None:
                    buf = unpack(buf).ravel()
                ref = self.expected[key]
                if ref.ndim == 2 and row_stride is not None:
                    rows = buf.reshape(-1, row_stride)
                    m, n = ref.shape
                    assert np.all(rows[m:] == 0) and np.all(rows[:, n:] == 0), key
                    got[key] = rows[:m, :n]
                    continue
                got[key] = buf[:ref.size].reshape(ref.shape)
                assert np.all(buf[ref.size:] == 0), f"{key} padding overwritten"
        finally:
            runner.stop()
        check(got, self.expected, self.meta)
        print(f"SUCCESS! PEs={width * height} params={self.p}")
