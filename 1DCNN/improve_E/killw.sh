#!/bin/bash
for p in $(pgrep -f "multiprocessing.spawn"); do
  [ "$p" = "$$" ] && continue
  if tr "\0" " " < /proc/$p/cmdline 2>/dev/null | grep -q "improve_E/../../.venv/bin/python -c"; then kill $p; fi
done
