#!/usr/bin/env bash
# Evaluate the TB-01_vector_add pair only. Options: [-v version] [-c case] [-a arch] [--triton]
exec "$(dirname "$0")/../run_op.sh" TB-01_vector_add "$@"
