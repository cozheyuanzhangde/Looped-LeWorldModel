#!/usr/bin/env bash
RUN_BASE="reacher_standard" DATA="dmc" ARCH="standard" \
  exec "$(dirname "$0")/_run.sh" "$@"
