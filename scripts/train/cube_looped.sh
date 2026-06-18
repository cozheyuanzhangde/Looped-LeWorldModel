#!/usr/bin/env bash
RUN_BASE="cube_looped" DATA="ogb" ARCH="looped" \
  exec "$(dirname "$0")/_run.sh" "$@"
