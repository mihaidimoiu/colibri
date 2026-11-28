#!/bin/bash
# The server case: one `coli serve` per run, 36 different chat requests of 128 tokens through it.
# One variable: QWEN_EXPERT_CACHE_BYTES (unset = a sixteenth of the RAM, against 8589934592).
V="$1"; C="$2"; SNAP="$3"
cd "$V" || exit 1
swap_mb() { sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/'; }
run() {  # name port [ENV=val]
  local name="$1" port="$2"; shift 2
  sleep 45
  cat "$SNAP"/model-*.safetensors > /dev/null
  local s0; s0=$(swap_mb)
  { date -u +%Y-%m-%dT%H:%M:%SZ; sysctl vm.swapusage; vm_stat | head -8; pmset -g batt | head -1; } > "$name.before"
  ( cd "$C" && exec env "$@" ./coli serve --model "$SNAP" --host 127.0.0.1 --port "$port" --auto-tier ) > "$name.server.log" 2>&1 &
  local pid=$!
  curl -s --retry 120 --retry-delay 2 --retry-connrefused --retry-all-errors "http://127.0.0.1:$port/v1/models" > /dev/null
  python3 -I "$V/client.py" "http://127.0.0.1:$port" "$V/$name.json" > "$name.client.log" 2>&1
  local rss; rss=$(ps -Ao rss,comm | awk '$2 ~ /qwen36$/ {s+=$1} END{printf "%.2f", s/1048576}')
  kill $pid 2>/dev/null; pkill -f "port $port" 2>/dev/null; wait $pid 2>/dev/null
  { date -u +%Y-%m-%dT%H:%M:%SZ; sysctl vm.swapusage; vm_stat | head -8; pmset -g batt | head -1; } > "$name.after"
  local s1; s1=$(swap_mb)
  echo "$name swap_mb=$s0->$s1 engine_rss_gb=$rss | $(grep '^block' "$name.client.log" | tr '\n' ';') | $(grep -o 'slots=[0-9]*' "$name.server.log" | head -1)" >> progress.txt
  if awk "BEGIN{exit !($s1 - $s0 > 512)}"; then echo "ABORT: swap grew by more than 512 MB in $name" >> progress.txt; exit 3; fi
}
: > progress.txt
T=QWEN_EXPERT_CACHE_BYTES=8589934592
run 00-warmup 8031 COLI_NOOP=1
run 01-B 8032 COLI_NOOP=1
run 02-T 8033 $T
run 03-T 8034 $T
run 04-B 8035 COLI_NOOP=1
run 05-B 8036 COLI_NOOP=1
run 06-T 8037 $T
echo DONE >> progress.txt
