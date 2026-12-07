#!/bin/bash
# Kernel profile of the Metal graph's decode: two lengths, the difference is 256 decode steps.
# $1 = engine, $2 = model folder, $3 = label, then extra env.
ENG="$1"; SNAP="$2"; L="$3"; shift 3
D="${OUT:?set OUT to a folder for the logs}"
head -c 2048 $(git rev-parse --show-toplevel)/docs/experiments/qwen36-prefetch-2026-10-18/chat.txt > "$D/prompt.txt"
for n in 64 320; do
  sleep 10
  env -i PATH=/usr/bin:/bin HOME="$HOME" SNAP="$SNAP" N_NEW=$n QWEN36_MTP=0 QWEN36_PROMPT_ROWS=1024 \
    QWEN_EXPERT_CACHE_BYTES=12884901888 "$@" "$ENG" 8 8 "$D/prompt.txt" > "$D/$L-$n.out" 2> "$D/$L-$n.err"
  echo "exit=$?" >> "$D/$L-$n.err"
done
