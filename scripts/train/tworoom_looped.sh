#!/usr/bin/env bash
RUN_BASE="tworoom_looped" DATA="tworoom" ARCH="looped" \
  exec "$(dirname "$0")/_run.sh" "$@"
