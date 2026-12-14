#!/usr/bin/env bash
# Evaluate the TB-20_gather_gemv pair only. Options: [-v version] [-c case] [-a arch] [--triton]
exec "$(dirname "$0")/../run_op.sh" TB-20_gather_gemv "$@"
