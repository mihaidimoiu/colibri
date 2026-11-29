#!/bin/bash
# One variable: QWEN36_MTP (0 = the head not used; 1 = the default with a head in the container).
E="$1"; ENG="$2"; SNAP="$3"
cd "$E" || exit 1
swap_mb() { sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/'; }
run() {  # name rest n_new extra-env...
  local name="$1" rest="$2" n="$3"; shift 3
  sleep "$rest"
  local s0; s0=$(swap_mb)
  /usr/bin/time -l env -i PATH=/usr/bin:/bin HOME="$HOME" SNAP="$SNAP" N_NEW="$n" QWEN36_PROMPT_ROWS=1024 \
      "$@" "$ENG" 8 8 "$E/prompt.txt" > "$name.out" 2> "$name.err"
  echo "exit=$?" >> "$name.err"
  local s1; s1=$(swap_mb)
  echo "$name $(shasum -a 256 "$name.out" | cut -d' ' -f1) swap_mb=$s0->$s1 $(grep -E '^Speed:' "$name.err") | $(grep -E 'hit rate' "$name.err") | $(grep -E '^TTFT' "$name.err") | footprint=$(grep 'peak memory footprint' "$name.err" | awk '{print $1}') | $(grep -E 'tokens/forward' "$name.err" | sed -E 's/.*run: //; s/ \| gate.*//') | $(grep 'exit=' "$name.err")" >> progress.txt
}
: > progress.txt
run 00-warmup 10 1024 QWEN36_MTP=0
i=1
for arm in B T T B B T T B; do
  if [ $arm = B ]; then run "$(printf '%02d' $i)-B" 30 1024 QWEN36_MTP=0; else run "$(printf '%02d' $i)-T" 30 1024 QWEN36_MTP=1; fi; i=$((i+1))
done
run exact-B 20 128 QWEN36_MTP=0 QWEN36_METAL_EXACT=1
run exact-T 20 128 QWEN36_MTP=1 QWEN36_METAL_EXACT=1
echo DONE >> progress.txt
