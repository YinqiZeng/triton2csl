#!/usr/bin/env bash
# Evaluate the TB-03_low_mem_dropout pair only. Options: [-v version] [-c case] [-a arch] [--triton]
exec "$(dirname "$0")/../run_op.sh" TB-03_low_mem_dropout "$@"
