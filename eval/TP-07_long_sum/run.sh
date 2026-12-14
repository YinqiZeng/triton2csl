#!/usr/bin/env bash
# Evaluate the TP-07_long_sum pair only. Options: [-v version] [-c case] [-a arch] [--triton]
exec "$(dirname "$0")/../run_op.sh" TP-07_long_sum "$@"
