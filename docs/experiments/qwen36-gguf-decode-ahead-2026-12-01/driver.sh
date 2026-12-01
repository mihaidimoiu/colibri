#!/bin/bash
# One variable: QWEN36_DECODE_AHEAD (0 = a decode step waits at every layer; 1 = the layers go out a
# window at a time until an expert is not cached), on a GGUF (the colibri-gguf-v1 link folder of
# unsloth's Qwen3.6-35B-A3B-UD-Q4_K_M.gguf), QWEN_EXPERT_CACHE_BYTES=12884901888 in both arms.
E="$1"; ENG="$2"; SNAP="$3"
cd "$E" || exit 1
swap_mb() { sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/'; }
run() {  # name rest extra-env...
  local name="$1" rest="$2"; shift 2
  sleep "$rest"
  local s0; s0=$(swap_mb)
  /usr/bin/time -l env -i PATH=/usr/bin:/bin HOME="$HOME" SNAP="$SNAP" N_NEW=1024 QWEN36_MTP=0 QWEN36_PROMPT_ROWS=1024 \
      QWEN36_WAIT_STATS=1 QWEN_EXPERT_CACHE_BYTES=12884901888 "$@" "$ENG" 8 8 "$E/prompt.txt" > "$name.out" 2> "$name.err"
  echo "exit=$?" >> "$name.err"
  local s1; s1=$(swap_mb)
  echo "$name $(shasum -a 256 "$name.out" | cut -d' ' -f1) swap_mb=$s0->$s1 $(grep -E '^Speed:' "$name.err") | $(grep -E 'hit rate' "$name.err") | footprint=$(grep 'peak memory footprint' "$name.err" | awk '{print $1}') | $(grep 'exit=' "$name.err")" >> progress.txt
  grep -E 'wait-stats|decode steps in' "$name.err" >> progress.txt
}
: > progress.txt
run "00-warmup" 10 QWEN36_DECODE_AHEAD=0
i=1
for arm in B T T B B T T B; do
  if [ $arm = B ]; then run "$(printf '%02d' $i)-B" 30 QWEN36_DECODE_AHEAD=0; else run "$(printf '%02d' $i)-T" 30 QWEN36_DECODE_AHEAD=1; fi; i=$((i+1))
done
for a in B T; do
  x=0; [ $a = T ] && x=1
  run "dump-$a" 20 N_NEW=256 DUMP="$E/dump-$a.f32" QWEN36_DECODE_AHEAD=$x
  echo "dump-$a logits sha256 $(shasum -a 256 "$E/dump-$a.f32" | cut -d' ' -f1) bytes $(ls -l "$E/dump-$a.f32" | awk '{print $5}')" >> progress.txt
  rm -f "$E/dump-$a.f32"
done
echo DONE >> progress.txt
