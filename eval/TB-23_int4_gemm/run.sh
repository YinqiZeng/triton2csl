#!/usr/bin/env bash
# Evaluate the TB-23_int4_gemm pair only. Options: [-v version] [-c case] [-a arch] [--triton]
exec "$(dirname "$0")/../run_op.sh" TB-23_int4_gemm "$@"
