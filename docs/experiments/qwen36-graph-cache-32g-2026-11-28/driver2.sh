#!/bin/bash
# Second series, after the 18 GiB arm wrote swap: QWEN_EXPERT_CACHE_BYTES unset (B) against 8589934592 (T8).
E="$1"; ENG="$2"; SNAP="$3"
cd "$E" || exit 1
swap_mb() { sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/'; }
run() {  # name arm rest extra-env...
  local name="$1" arm="$2" rest="$3"; shift 3
  local extra=""; [ "$arm" = T8 ] && extra="QWEN_EXPERT_CACHE_BYTES=8589934592"
  sleep "$rest"
  cat "$SNAP"/model-*.safetensors > /dev/null
  local s0; s0=$(swap_mb)
  { date -u +%Y-%m-%dT%H:%M:%SZ; sysctl vm.swapusage; vm_stat | head -8; vm_stat | grep -E "Swapins|Swapouts"; } > "$name.before"
  /usr/bin/time -l env -i PATH=/usr/bin:/bin HOME="$HOME" SNAP="$SNAP" N_NEW=256 QWEN36_MTP=0 QWEN36_PROMPT_ROWS=1024 \
      $extra "$@" "$ENG" 8 8 "$E/prompt.txt" > "$name.out" 2> "$name.err"
  echo "exit=$?" >> "$name.err"
  { date -u +%Y-%m-%dT%H:%M:%SZ; sysctl vm.swapusage; vm_stat | head -8; vm_stat | grep -E "Swapins|Swapouts"; } > "$name.after"
  local s1; s1=$(swap_mb)
  echo "$name $arm $(shasum -a 256 "$name.out" | cut -d' ' -f1) swap_mb=$s0->$s1 $(grep -E '^Speed:' "$name.err") | $(grep -E 'hit rate' "$name.err") | $(grep -E '^TTFT' "$name.err") | $(grep 'exit=' "$name.err")" >> progress.txt
  if awk "BEGIN{exit !($s1 - $s0 > 512)}"; then echo "ABORT: swap grew by more than 512 MB in $name" >> progress.txt; exit 3; fi
}
: > progress.txt
run s00-warmup B 60
i=1
for arm in B T8 T8 B B T8 T8 B; do run "$(printf 's%02d' $i)-$arm" "$arm" 60; i=$((i+1)); done
for arm in B T8; do run "timers-$arm" "$arm" 20 COLI_TIMERS=1; done
for arm in B T8; do
  run "dump-$arm" "$arm" 20 DUMP="$E/dump-$arm.f32"
  shasum -a 256 "$E/dump-$arm.f32" >> dump-hashes.txt; ls -l "$E/dump-$arm.f32" >> dump-hashes.txt; rm -f "$E/dump-$arm.f32"
done
echo DONE >> progress.txt
