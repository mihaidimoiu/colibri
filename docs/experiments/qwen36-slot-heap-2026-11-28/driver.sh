#!/bin/bash
# One variable: QWEN36_SLOT_HEAP (0 = a buffer a slot, the code before; unset = slots cut from heaps).
# Series 8g: QWEN_EXPERT_CACHE_BYTES=8589934592 in both arms. Series def: the default cache in both.
E="$1"; ENG="$2"; SNAP="$3"
cd "$E" || exit 1
swap_mb() { sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/'; }
run() {  # name rest extra-env...
  local name="$1" rest="$2"; shift 2
  sleep "$rest"
  cat "$SNAP"/model-*.safetensors > /dev/null
  local s0; s0=$(swap_mb)
  { date -u +%Y-%m-%dT%H:%M:%SZ; sysctl vm.swapusage; vm_stat | head -8; } > "$name.before"
  /usr/bin/time -l env -i PATH=/usr/bin:/bin HOME="$HOME" SNAP="$SNAP" N_NEW=1024 QWEN36_MTP=0 QWEN36_PROMPT_ROWS=1024 \
      "$@" "$ENG" 8 8 "$E/prompt.txt" > "$name.out" 2> "$name.err"
  echo "exit=$?" >> "$name.err"
  { date -u +%Y-%m-%dT%H:%M:%SZ; sysctl vm.swapusage; vm_stat | head -8; } > "$name.after"
  local s1; s1=$(swap_mb)
  echo "$name $(shasum -a 256 "$name.out" | cut -d' ' -f1) swap_mb=$s0->$s1 $(grep -E '^Speed:' "$name.err") | $(grep -E 'hit rate' "$name.err") | $(grep -E '^TTFT' "$name.err") | footprint=$(grep 'peak memory footprint' "$name.err" | awk '{print $1}') | $(grep 'exit=' "$name.err")" >> progress.txt
  if awk "BEGIN{exit !($s1 - $s0 > 512)}"; then echo "ABORT: swap grew by more than 512 MB in $name" >> progress.txt; exit 3; fi
}
: > progress.txt
C8="QWEN_EXPERT_CACHE_BYTES=8589934592"
run 8g-00-warmup 30 $C8 QWEN36_SLOT_HEAP=0
i=1
for arm in B T T B B T T B; do
  if [ $arm = B ]; then run "8g-$(printf '%02d' $i)-B" 60 $C8 QWEN36_SLOT_HEAP=0; else run "8g-$(printf '%02d' $i)-T" 60 $C8; fi; i=$((i+1))
done
run def-00-warmup 60 QWEN36_SLOT_HEAP=0
i=1
for arm in B T T B B T T B; do
  if [ $arm = B ]; then run "def-$(printf '%02d' $i)-B" 60 QWEN36_SLOT_HEAP=0; else run "def-$(printf '%02d' $i)-T" 60; fi; i=$((i+1))
done
for t in "8g-timers-B $C8 QWEN36_SLOT_HEAP=0" "8g-timers-T $C8" "def-timers-B QWEN36_SLOT_HEAP=0" "def-timers-T"; do
  set -- $t; n=$1; shift; run "$n" 20 COLI_TIMERS=1 "$@"
done
for t in "8g-dump-B $C8 QWEN36_SLOT_HEAP=0" "8g-dump-T $C8"; do
  set -- $t; n=$1; shift; run "$n" 20 DUMP="$E/$n.f32" "$@"
  shasum -a 256 "$E/$n.f32" | cut -d' ' -f1 >> dump-hashes.txt; ls -l "$E/$n.f32" | awk '{print $5}' >> dump-hashes.txt; rm -f "$E/$n.f32"
done
echo DONE >> progress.txt
