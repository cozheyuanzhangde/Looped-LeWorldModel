#!/usr/bin/env bash
RUN_BASE="tworoom_standard" DATA="tworoom" ARCH="standard" \
  exec "$(dirname "$0")/_run.sh" "$@"
