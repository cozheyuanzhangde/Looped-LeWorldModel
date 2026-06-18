#!/usr/bin/env bash
RUN_BASE="cube_standard" DATA="ogb" ARCH="standard" \
  exec "$(dirname "$0")/_run.sh" "$@"
