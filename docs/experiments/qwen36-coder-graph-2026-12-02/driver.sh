#!/bin/bash
# Qwen3-Coder-30B-A3B (unsloth UD-Q4_K_XL GGUF), default expert cache, 256 tokens. Two series, one variable each:
#   engine  COLI_METAL=0 (the CPU engine, as before) against unset (the Metal graph)
#   ahead   QWEN36_DECODE_AHEAD=0 against unset (on), on the graph
E="$1"; ENG="$2"; SNAP="$3"
cd "$E" || exit 1
swap_mb() { sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/'; }
run() {  # name rest extra-env...
  local name="$1" rest="$2"; shift 2
  sleep "$rest"
  local s0; s0=$(swap_mb)
  /usr/bin/time -l env -i PATH=/usr/bin:/bin HOME="$HOME" SNAP="$SNAP" N_NEW=256 QWEN36_PROMPT_ROWS=1024 \
      QWEN36_WAIT_STATS=1 "$@" "$ENG" 8 8 "$E/prompt.txt" > "$name.out" 2> "$name.err"
  echo "exit=$?" >> "$name.err"
  local s1; s1=$(swap_mb)
  echo "$name $(shasum -a 256 "$name.out" | cut -d' ' -f1) swap_mb=$s0->$s1 $(grep -E '^Speed:' "$name.err") | $(grep -E 'hit rate' "$name.err") | footprint=$(grep 'peak memory footprint' "$name.err" | awk '{print $1}') | $(grep 'exit=' "$name.err")" >> progress.txt
  grep -E 'wait-stats|decode steps in|graph is off|graph ready' "$name.err" >> progress.txt
}
series() {  # label "baseline env" "trial env"
  local label="$1" b="$2" t="$3" i=1
  run "$label-00-warmup" 10 $b
  for arm in B T T B B T T B; do
    if [ $arm = B ]; then run "$label-$(printf '%02d' $i)-B" 20 $b; else run "$label-$(printf '%02d' $i)-T" 20 $t; fi
    i=$((i+1))
  done
}
: > progress.txt
series engine "COLI_METAL=0" "QWEN36_DECODE_AHEAD=1"
series ahead "QWEN36_DECODE_AHEAD=0" "QWEN36_DECODE_AHEAD=1"
echo DONE >> progress.txt
