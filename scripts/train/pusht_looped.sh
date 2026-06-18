#!/usr/bin/env bash
RUN_BASE="pusht_looped" DATA="pusht" ARCH="looped" \
  exec "$(dirname "$0")/_run.sh" "$@"
