#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
exec bash ../../tb_commands.sh "Z H N_CTX HEAD_DIM causal BLOCK_M BLOCK_N" "$@"
