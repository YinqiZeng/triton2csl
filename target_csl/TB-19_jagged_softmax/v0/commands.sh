#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
exec bash ../../tb_commands.sh "M batch total_rows BLOCK_SIZE_M BLOCK_SIZE_RAGGED capacity" "$@"
