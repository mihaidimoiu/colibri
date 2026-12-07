#!/bin/bash
# The fork's dry run of a merge: does an upstream pull request, or upstream's dev, still go
# into this fork's main with the fork's own work (the Metal graph's decode ahead, residency,
# Qwen3-Coder, embeddings) intact? Nothing here touches main or the working tree.
#
#   c/tools/fork_try_merge.sh 3171          # upstream pull request #3171
#   c/tools/fork_try_merge.sh upstream/dev  # what the next merge of upstream's dev would bring
#
# It fetches upstream, merges the target into a copy of main in a temporary worktree, and
# prints the conflicting files. Without conflicts it runs `make -C c check`, builds the Metal
# engine and runs the Metal graph's tests there, then removes the worktree. With conflicts it
# stops and leaves the worktree for a look (its path is printed; remove it with
# `git worktree remove --force <path>`).
set -u
target="${1:?usage: fork_try_merge.sh <pull request number | ref>}"
root="$(git rev-parse --show-toplevel)" || exit 2
cd "$root" || exit 2
git fetch -q upstream || { echo "fetch of upstream failed"; exit 2; }
if [[ "$target" =~ ^[0-9]+$ ]]; then
  ref="fork-try-pr-$target"
  git fetch -q upstream "pull/$target/head:$ref" -f || { echo "no pull request #$target"; exit 2; }
else
  ref="$target"
fi
tree="$(mktemp -d "${TMPDIR:-/tmp}/fork-try.XXXXXX")"
git worktree add -q --detach "$tree" main || exit 2
cd "$tree" || exit 2
echo "merging $ref ($(git rev-parse --short "$ref")) into main ($(git rev-parse --short main)) in $tree"
if ! git merge -q --no-edit "$ref" > merge.log 2>&1; then
  echo "CONFLICTS:"
  git diff --name-only --diff-filter=U | sed 's/^/  /'
  echo "the worktree is kept: $tree"
  exit 1
fi
status=0
make -C c check > check.log 2>&1 || status=1
grep -E "^Ran |^OK|^FAILED" check.log | tail -3
if [ "$(uname -s)" = Darwin ]; then
  if make -C c qwen36 METAL=1 > metal.log 2>&1 && make -C c test-qwen36-graph METAL=1 >> metal.log 2>&1; then
    grep -E "^Ran |^OK" metal.log | tail -2
  else
    echo "Metal build or graph tests FAILED (metal.log)"; status=1
  fi
fi
if [ $status = 0 ]; then
  echo "CLEAN: $ref merges into main and every check passes"
  cd "$root" && git worktree remove --force "$tree"
else
  echo "FAILED: logs in $tree (check.log, metal.log)"
fi
[[ "$target" =~ ^[0-9]+$ ]] && git -C "$root" branch -q -D "$ref" 2>/dev/null
exit $status
