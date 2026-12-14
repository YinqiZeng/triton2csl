#!/usr/bin/env bash
# Evaluate the TB-13_cross_entropy pair only. Options: [-v version] [-c case] [-a arch] [--triton]
exec "$(dirname "$0")/../run_op.sh" TB-13_cross_entropy "$@"
