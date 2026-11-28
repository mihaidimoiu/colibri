#!/bin/bash
# One variable: QWEN_EXPERT_CACHE_BYTES. Arms: B (unset), T18 (18133549056), T8 (8589934592).
E="$1"; ENG="$2"; SNAP="$3"
cd "$E" || exit 1
arm_env() { case "$1" in B) echo "";; T18) echo "QWEN_EXPERT_CACHE_BYTES=18133549056";; T8) echo "QWEN_EXPERT_CACHE_BYTES=8589934592";; esac; }
run() {  # name arm rest extra-env...
  local name="$1" arm="$2" rest="$3"; shift 3
  sleep "$rest"
  cat "$SNAP"/model-*.safetensors > /dev/null
  { date -u +%Y-%m-%dT%H:%M:%SZ; sysctl vm.swapusage; vm_stat | head -8; } > "$name.before"
  /usr/bin/time -l env -i PATH=/usr/bin:/bin HOME="$HOME" SNAP="$SNAP" N_NEW=256 QWEN36_MTP=0 QWEN36_PROMPT_ROWS=1024 \
      $(arm_env "$arm") "$@" "$ENG" 8 8 "$E/prompt.txt" > "$name.out" 2> "$name.err"
  echo "exit=$?" >> "$name.err"
  { date -u +%Y-%m-%dT%H:%M:%SZ; sysctl vm.swapusage; vm_stat | head -8; } > "$name.after"
  echo "$name $arm $(shasum -a 256 "$name.out" | cut -d' ' -f1) $(grep -E '^Speed:' "$name.err") | $(grep -E 'hit rate' "$name.err") | $(grep -E '^TTFT' "$name.err") | $(grep 'exit=' "$name.err")" >> progress.txt
}
: > progress.txt
run 00-warmup B 5
i=1
for arm in B T18 T8 T8 T18 B B T18 T8 T8 T18 B; do
  run "$(printf '%02d' $i)-$arm" "$arm" 60; i=$((i+1))
done
for arm in B T18 T8; do run "timers-$arm" "$arm" 20 COLI_TIMERS=1; done
for arm in B T18 T8; do
  run "dump-$arm" "$arm" 20 DUMP="$E/dump-$arm.f32"
  shasum -a 256 "$E/dump-$arm.f32" >> dump-hashes.txt; ls -l "$E/dump-$arm.f32" >> dump-hashes.txt; rm -f "$E/dump-$arm.f32"
done
echo DONE >> progress.txt
