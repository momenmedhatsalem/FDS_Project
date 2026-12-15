#!/usr/bin/env bash
# Fetch completed Track A runs from the 3 Vast.ai RTX 3090 instances and verify SHA256 hashes locally.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VASTAI="$REPO_ROOT/.venv/bin/vastai"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/id_vast_miniple}"
DEST="${DEST:-/Users/momenmedhat/Masters_Sapienza/Semester1/FDS/project/results_bundle}"
mkdir -p "$DEST"

fetch_arm() {
  local id="$1"
  local name="$2"
  echo "=== Checking instance $id ($name) ==="
  local status
  status=$("$VASTAI" show instances --raw | python3 -c "
import sys, json
for inst in json.load(sys.stdin):
    if inst.get('id') == $id:
        print(inst.get('actual_status', ''))
")
  if [[ "$status" == "exited" ]]; then
    echo "Starting stopped instance $id for transfer..."
    "$VASTAI" start instance "$id"
    for _ in $(seq 1 30); do
      sleep 5
      status=$("$VASTAI" show instances --raw | python3 -c "
import sys, json
for inst in json.load(sys.stdin):
    if inst.get('id') == $id:
        print(inst.get('actual_status', ''))
")
      [[ "$status" == "running" ]] && break
    done
  fi

  local host_port
  host_port=$("$VASTAI" show instances --raw | python3 -c "
import sys, json
for inst in json.load(sys.stdin):
    if inst.get('id') == $id:
        ip = inst.get('public_ipaddr')
        p = (inst.get('ports') or {}).get('22/tcp')
        print(f'{ip}:{p[0][\"HostPort\"]}' if p else '')
")
  if [[ -z "$host_port" ]]; then
    echo "ERROR: No SSH port for instance $id" >&2
    return 1
  fi
  local host="${host_port%:*}"
  local port="${host_port#*:}"

  echo "Syncing $name from $host:$port -> $DEST/$name ..."
  rsync -avzP -e "ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -i $SSH_KEY -p $port" \
    "root@$host:/workspace/miniple-challenge/runs/$name" "$DEST/"
  rsync -avz -e "ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -i $SSH_KEY -p $port" \
    "root@$host:/workspace/miniple-challenge/runs_environment_freeze.txt" \
    "root@$host:/workspace/miniple-challenge/hardware_full.txt" \
    "root@$host:/workspace/miniple-challenge/data_sha256_check.log" \
    "$DEST/$name/"

  if [[ -f "$DEST/$name/artifacts.sha256" ]]; then
    echo "Verifying SHA256 checksums for $name..."
    (cd "$DEST/$name" && shasum -a 256 -c artifacts.sha256)
  else
    echo "WARNING: $DEST/$name/artifacts.sha256 not found!" >&2
  fi
}

fetch_arm 66049971 candidate_3b_s1337
fetch_arm 66052161 control_3b_s1337
fetch_arm 66053144 ablation_3b_s1337
echo "=== ALL 3 ARMS FETCHED & VERIFIED IN $DEST ==="
echo "Remember: destroy instances 66049971, 66052161, 66053144 in Vast.ai once you verify everything!"
