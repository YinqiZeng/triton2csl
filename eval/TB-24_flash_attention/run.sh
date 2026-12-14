#!/usr/bin/env bash
# Evaluate the TB-24_flash_attention pair only. Options: [-v version] [-c case] [-a arch] [--triton]
exec "$(dirname "$0")/../run_op.sh" TB-24_flash_attention "$@"
