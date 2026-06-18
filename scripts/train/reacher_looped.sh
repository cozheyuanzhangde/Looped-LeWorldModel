#!/usr/bin/env bash
RUN_BASE="reacher_looped" DATA="dmc" ARCH="looped" \
  exec "$(dirname "$0")/_run.sh" "$@"
