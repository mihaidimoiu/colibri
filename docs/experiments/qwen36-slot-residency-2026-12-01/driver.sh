#!/bin/bash
# Five series, one variable each, QWEN_EXPERT_CACHE_BYTES=12884901888 in every run:
#   res-gguf-256    QWEN36_SLOT_RESIDENCY 0 against unset (on), QWEN36_DECODE_AHEAD=0, the GGUF, 256 tokens
#   res-cont-1024   the same on the container, 1,024 tokens
#   ahead-cont-1024 QWEN36_DECODE_AHEAD 0 against 1, the residency set on in both, the container, 1,024 tokens
#   ahead-gguf-256  the same on the GGUF, 256 tokens
#   ahead-gguf-1024 the same on the GGUF, 1,024 tokens
E="$1"; ENG="$2"; CONT="$3"; GGUF="$4"
cd "$E" || exit 1
swap_mb() { sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/'; }
run() {  # name rest snap n extra-env...
  local name="$1" rest="$2" snap="$3" n="$4"; shift 4
  sleep "$rest"
  local s0; s0=$(swap_mb)
  /usr/bin/time -l env -i PATH=/usr/bin:/bin HOME="$HOME" SNAP="$snap" N_NEW="$n" QWEN36_MTP=0 QWEN36_PROMPT_ROWS=1024 \
      QWEN36_WAIT_STATS=1 QWEN_EXPERT_CACHE_BYTES=12884901888 "$@" "$ENG" 8 8 "$E/prompt.txt" > "$name.out" 2> "$name.err"
  echo "exit=$?" >> "$name.err"
  local s1; s1=$(swap_mb)
  echo "$name $(shasum -a 256 "$name.out" | cut -d' ' -f1) swap_mb=$s0->$s1 $(grep -E '^Speed:' "$name.err") | $(grep -E 'hit rate' "$name.err") | footprint=$(grep 'peak memory footprint' "$name.err" | awk '{print $1}') | $(grep 'exit=' "$name.err")" >> progress.txt
  grep -E 'wait-stats|decode steps in|kept resident' "$name.err" >> progress.txt
}
series() {  # label snap n "baseline env" "trial env"
  local label="$1" snap="$2" n="$3" b="$4" t="$5" i=1
  run "$label-00-warmup" 10 "$snap" "$n" $b
  for arm in B T T B B T T B; do
    if [ $arm = B ]; then run "$label-$(printf '%02d' $i)-B" 20 "$snap" "$n" $b; else run "$label-$(printf '%02d' $i)-T" 20 "$snap" "$n" $t; fi
    i=$((i+1))
  done
}
: > progress.txt
series res-gguf-256 "$GGUF" 256 "QWEN36_DECODE_AHEAD=0 QWEN36_SLOT_RESIDENCY=0" "QWEN36_DECODE_AHEAD=0"
series res-cont-1024 "$CONT" 1024 "QWEN36_DECODE_AHEAD=0 QWEN36_SLOT_RESIDENCY=0" "QWEN36_DECODE_AHEAD=0"
series ahead-cont-1024 "$CONT" 1024 "QWEN36_DECODE_AHEAD=0" "QWEN36_DECODE_AHEAD=1"
series ahead-gguf-256 "$GGUF" 256 "QWEN36_DECODE_AHEAD=0" "QWEN36_DECODE_AHEAD=1"
series ahead-gguf-1024 "$GGUF" 1024 "QWEN36_DECODE_AHEAD=0" "QWEN36_DECODE_AHEAD=1"
for a in B T; do   # the residency set changes no logits: 256 tokens of the container
  x=""; [ $a = B ] && x="QWEN36_SLOT_RESIDENCY=0"
  run "dump-$a" 10 "$CONT" 256 QWEN36_DECODE_AHEAD=0 DUMP="$E/dump-$a.f32" $x
  echo "dump-$a logits sha256 $(shasum -a 256 "$E/dump-$a.f32" | cut -d' ' -f1) bytes $(ls -l "$E/dump-$a.f32" | awk '{print $5}')" >> progress.txt
  rm -f "$E/dump-$a.f32"
done
echo DONE >> progress.txt
