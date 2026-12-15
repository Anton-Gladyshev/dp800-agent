#!/bin/bash
# Stage the whole archive before publishing any file. The ledger commits the handoff last.
set -euo pipefail
umask 077
runs=$1
[[ "$runs" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ && -d "$runs" && ! -L "$runs" ]] || exit 2
if [[ -e "$runs/ledger.jsonl" || -L "$runs/ledger.jsonl" ]]; then
    echo "Refusing to overwrite the worker ledger." >&2
    exit 1
fi
stage=$(mktemp -d "$runs/.handoff.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
tar -xkf - -C "$stage"
[[ -s "$stage/$runs/ledger.jsonl" && ! -L "$stage/$runs/ledger.jsonl" ]] || exit 2
shopt -s nullglob
for state in "$stage/$runs"/*/state.json; do
    dest=${state#"$stage/"}
    [[ -s "$state" && ! -L "$state" && ! -L "${dest%/*}" && ! -L "$dest" ]] || exit 2
    mkdir -p "${dest%/*}"
    # A previous interrupted transfer may already have linked the same state.
    if [[ -e "$dest" ]]; then
        cmp -s "$state" "$dest" || { echo "Refusing to overwrite a different arm selection." >&2; exit 1; }
    else
        ln "$state" "$dest"
    fi
done
ln "$stage/$runs/ledger.jsonl" "$runs/ledger.jsonl"
