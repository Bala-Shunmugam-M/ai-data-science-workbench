#!/bin/sh
# CI twin of .githooks/pre-push: works out which commits a push or pull request adds, then runs
# the hook itself on them, so the rules live in one file.
# Usage: privacy_scan.sh <base sha | empty | zeros> <head sha> <default branch>   (needs fetch-depth: 0)
base=$1 head=$2 default=$3
zero=0000000000000000000000000000000000000000
[ "$head" = "$zero" ] && exit 0                                   # a branch or tag deletion adds nothing
if [ -z "$base" ] || [ "$base" = "$zero" ] || ! git cat-file -e "$base^{commit}" 2>/dev/null; then
  # new branch, or a force-push whose old tip is gone: new = not yet on the default branch
  mb=$(git merge-base "origin/$default" "$head") ||
    { echo "privacy-scan: $head shares no history with origin/$default; refusing." >&2; exit 1; }
  if [ "$mb" = "$head" ] && [ -n "$base" ] && [ "$base" != "$zero" ]; then
    echo "privacy-scan: history of the default branch was rewritten; cannot tell which commits are new." >&2
    echo "privacy-scan: check them by hand, then re-run this job once it is safe." >&2
    exit 1
  fi
  base=$mb
fi
printf 'refs/heads/ci %s refs/heads/ci %s\n' "$head" "$base" | sh "$(git rev-parse --show-toplevel)/.githooks/pre-push"
