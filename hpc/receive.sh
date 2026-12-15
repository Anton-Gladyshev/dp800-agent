#!/bin/bash
# Receive an immutable request on the login host. Reject a reused tag if the input changed.
set -euo pipefail
req=$1
dir=$(dirname "$req")
mkdir -p "$dir"
tmp=$(mktemp "$dir/.request.XXXXXXXX")
trap 'rm -f -- "$tmp"' EXIT
cat >"$tmp"
if ! ln "$tmp" "$req" 2>/dev/null; then
    cmp "$tmp" "$req" || { echo "Existing request differs. Use a fresh runs folder." >&2; exit 2; }
fi
