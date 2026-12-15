#!/bin/bash
# On the worker login node, independently of Slurm and the training container.
set -euo pipefail
umask 077
dir=$(dirname "$1")
mkdir -p "$dir"
# A resumed iteration can discover different sources. Keep its transfer private and
# temporary, separate from immutable training requests and the final ledger.
request=$(mktemp "$dir/.fetch.XXXXXXXX")
trap 'rm -f -- "$request"' EXIT
cat >"$request"
python3 -m scripts.find_data --download "$3" --max-gb "$2" --sources "$request" --out "$dir" --json-log
