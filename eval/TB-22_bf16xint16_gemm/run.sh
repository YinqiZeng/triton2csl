#!/usr/bin/env bash
# Evaluate the TB-22_bf16xint16_gemm pair only. Options: [-v version] [-c case] [-a arch] [--triton]
exec "$(dirname "$0")/../run_op.sh" TB-22_bf16xint16_gemm "$@"
