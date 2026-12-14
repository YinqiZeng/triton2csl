#!/usr/bin/env bash
# Evaluate the TB-09_layer_norm pair only. Options: [-v version] [-c case] [-a arch] [--triton]
exec "$(dirname "$0")/../run_op.sh" TB-09_layer_norm "$@"
