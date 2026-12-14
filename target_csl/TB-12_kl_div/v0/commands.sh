#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
exec bash ../../tb_commands.sh "M N BLOCK_SIZE log_target" "$@"
