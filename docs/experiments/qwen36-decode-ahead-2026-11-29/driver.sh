#!/bin/bash
# One variable: QWEN36_DECODE_AHEAD (unset = a decode step waits at every layer; 1 = one batch a step).
# Both arms: QWEN_EXPERT_CACHE_BYTES=18133549056, every routed expert of the model.
E="$1"; ENG="$2"; SNAP="$3"
cd "$E" || exit 1
swap_mb() { sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/'; }
run() {  # name rest n_new extra-env...
  local name="$1" rest="$2" n="$3"; shift 3
  sleep "$rest"
  local s0; s0=$(swap_mb)
  /usr/bin/time -l env -i PATH=/usr/bin:/bin HOME="$HOME" SNAP="$SNAP" N_NEW="$n" QWEN36_MTP=0 QWEN36_PROMPT_ROWS=1024 \
      QWEN36_WAIT_STATS=1 QWEN_EXPERT_CACHE_BYTES=18133549056 "$@" "$ENG" 8 8 "$E/prompt.txt" > "$name.out" 2> "$name.err"
  echo "exit=$?" >> "$name.err"
  local s1; s1=$(swap_mb)
  echo "$name $(shasum -a 256 "$name.out" | cut -d' ' -f1) swap_mb=$s0->$s1 $(grep -E '^Speed:' "$name.err") | $(grep -E '^TTFT' "$name.err") | footprint=$(grep 'peak memory footprint' "$name.err" | awk '{print $1}') | $(grep -E 'resident weights loaded' "$name.err" | sed -E 's/ \|.*//') | $(grep 'exit=' "$name.err")" >> progress.txt
  grep -E 'wait-stats' "$name.err" >> progress.txt
}
: > progress.txt
run 00-warmup 10 1024
i=1
for arm in B T T B B T T B; do
  if [ $arm = B ]; then run "$(printf '%02d' $i)-B" 30 1024; else run "$(printf '%02d' $i)-T" 30 1024 QWEN36_DECODE_AHEAD=1; fi; i=$((i+1))
done
for a in B T; do
  x=""; [ $a = T ] && x="QWEN36_DECODE_AHEAD=1"
  run "dump-$a" 20 256 DUMP="$E/dump-$a.f32" $x
  echo "dump-$a logits sha256 $(shasum -a 256 "$E/dump-$a.f32" | cut -d' ' -f1) bytes $(ls -l "$E/dump-$a.f32" | awk '{print $5}')" >> progress.txt
  rm -f "$E/dump-$a.f32"
done
echo DONE >> progress.txt
