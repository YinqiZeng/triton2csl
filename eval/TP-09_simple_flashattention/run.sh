#!/usr/bin/env bash
# Evaluate the TP-09_simple_flashattention pair only. Options: [-v version] [-c case] [-a arch] [--triton]
exec "$(dirname "$0")/../run_op.sh" TP-09_simple_flashattention "$@"
