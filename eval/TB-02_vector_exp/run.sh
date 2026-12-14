#!/usr/bin/env bash
# Evaluate the TB-02_vector_exp pair only. Options: [-v version] [-c case] [-a arch] [--triton]
exec "$(dirname "$0")/../run_op.sh" TB-02_vector_exp "$@"
