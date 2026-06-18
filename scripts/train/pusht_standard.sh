#!/usr/bin/env bash
RUN_BASE="pusht_standard" DATA="pusht" ARCH="standard" \
  exec "$(dirname "$0")/_run.sh" "$@"
