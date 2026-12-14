#!/usr/bin/env bash
# Evaluate the TB-15_moe_fused_mul_sum pair only. Options: [-v version] [-c case] [-a arch] [--triton]
exec "$(dirname "$0")/../run_op.sh" TB-15_moe_fused_mul_sum "$@"
