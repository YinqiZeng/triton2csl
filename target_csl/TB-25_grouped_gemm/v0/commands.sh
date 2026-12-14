#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
exec bash ../../tb_commands.sh "NUM_SMS BLOCK_SIZE_M BLOCK_SIZE_N BLOCK_SIZE_K groups a_size b_size slots" "$@"
