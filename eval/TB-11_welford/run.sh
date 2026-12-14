#!/usr/bin/env bash
# Evaluate the TB-11_welford pair only. Options: [-v version] [-c case] [-a arch] [--triton]
exec "$(dirname "$0")/../run_op.sh" TB-11_welford "$@"
