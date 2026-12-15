#!/usr/bin/env bash
# Train every config in configs/b2plus sequentially (validation only), logging to runs/b2plus/<name>.log
cd "$(dirname "$0")"
mkdir -p runs/b2plus
for cfg in configs/b2plus/*.json; do
  n=$(basename "$cfg" .json)
  [ -f "runs/b2plus/$n/results.json" ] && continue
  echo "=== $n $(date +%T)"
  .venv/Scripts/python -u train.py --config "$cfg" --out "runs/b2plus/$n" 2>&1 | grep --line-buffered -v -i -E "warn|symlink" > "runs/b2plus/$n.log"
  tail -1 "runs/b2plus/$n.log" | cut -c1-200
done
echo "=== queue done $(date +%T)"
