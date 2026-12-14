#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
exec bash ../../tb_commands.sh "V D N BLOCK_SIZE_M BLOCK_SIZE_N" "$@"
