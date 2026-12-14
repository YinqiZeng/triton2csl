#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
exec bash ../../tb_commands.sh "M K top_k BLOCK_M BLOCK_K has_map" "$@"
