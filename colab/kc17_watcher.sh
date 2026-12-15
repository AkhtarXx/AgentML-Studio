#!/bin/bash
# KC17 watcher — polls the VM's state file, extracts every artifact as it lands.
# Exits when the ladder reports KC17_DONE, after a hard cap, or when the
# session has been unreachable for 6 consecutive polls (~30 min).
S=w5-boxplots
R=/mnt/c/Users/hp/.local/share/opencode/worktree/e8bf76/w5-boxplots/colab/kc17_results
COLAB="$HOME/.local/bin/colab --auth=adc"
mkdir -p "$R"
LOG="$R/watcher.log"
POLL=180
HARD_CAP_S=41400   # 11.5 h
MISSES_ALLOWED=6
start=$(date +%s)
misses=0

note() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
touch "$LOG"
note "watcher started"
echo "watcher heartbeat: started $(date -u +%FT%TZ)"

while true; do
  now=$(date +%s)
  if [ $((now - start)) -gt $HARD_CAP_S ]; then note "hard cap reached"; echo "watcher: hard cap reached"; exit 0; fi

  if ! timeout 90 $COLAB sessions >/dev/null 2>&1; then
    misses=$((misses + 1))
    note "session unreachable (miss $misses)"
    if [ "$misses" -ge $MISSES_ALLOWED ]; then note "session gone — exiting"; exit 0; fi
    sleep $POLL; continue
  fi
  misses=0

  timeout 120 $COLAB download -s $S /content/kc17_state.jsonl "$R/kc17_state.jsonl" >/dev/null 2>&1

  LIST=$(timeout 120 $COLAB ssh -s $S -- 'ls -1 /content/runs/*.json /content/data/boxplots_*_manifest.json /content/data/canonical_columns.json 2>/dev/null' 2>/dev/null)
  if [ -n "$LIST" ]; then
    echo "$LIST" | while read -r remote; do
      base=$(basename "$remote")
      if [ ! -s "$R/$base" ]; then
        if timeout 600 $COLAB download -s $S "$remote" "$R/$base" >/dev/null 2>&1; then
          note "downloaded $base ($(stat -c%s "$R/$base" 2>/dev/null) B)"
        else
          note "download FAILED $base (will retry next poll)"
          rm -f "$R/$base"
        fi
      fi
    done
  fi

  if [ -s "$R/kc17_state.jsonl" ] && grep -q phase_error "$R/kc17_state.jsonl" 2>/dev/null; then
    note "phase_error seen in state — final sweep and exit"
    LIST=$(timeout 120 $COLAB ssh -s $S -- 'ls -1 /content/runs/*.json /content/data/boxplots_*_manifest.json /content/data/canonical_columns.json 2>/dev/null' 2>/dev/null)
    echo "$LIST" | while read -r remote; do
      base=$(basename "$remote")
      if [ ! -s "$R/$base" ]; then
        timeout 900 $COLAB download -s $S "$remote" "$R/$base" >/dev/null 2>&1 || rm -f "$R/$base"
      fi
    done
    note "watcher done (phase_error)"
    exit 0
  fi

  if [ -s "$R/kc17_state.jsonl" ] && grep -q KC17_DONE "$R/kc17_state.jsonl" 2>/dev/null; then
    note "KC17_DONE seen in state — final sweep"
    # final sweep: loop until no new files appear twice in a row
    for i in 1 2; do
      LIST=$(timeout 120 $COLAB ssh -s $S -- 'ls -1 /content/runs/*.json /content/data/boxplots_*_manifest.json /content/data/canonical_columns.json 2>/dev/null' 2>/dev/null)
      echo "$LIST" | while read -r remote; do
        base=$(basename "$remote")
        if [ ! -s "$R/$base" ]; then
          timeout 900 $COLAB download -s $S "$remote" "$R/$base" >/dev/null 2>&1 || rm -f "$R/$base"
        fi
      done
      sleep 20
    done
    note "watcher done (KC17_DONE)"
    exit 0
  fi
  echo "watcher heartbeat: $(date -u +%FT%TZ) files=$(ls "$R" 2>/dev/null | wc -l) misses=$misses"
  sleep $POLL
done
