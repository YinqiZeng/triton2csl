#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
exec bash ../../tb_commands.sh "M N K BLOCK_M BLOCK_N BLOCK_K" "$@"
