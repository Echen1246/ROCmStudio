#!/usr/bin/env bash
# Live monitor for a ROCm Studio training run on the GPU droplet.
#
# Usage from your laptop:
#   ./scripts/watch_run.sh           # tails everything
#   ./scripts/watch_run.sh logs      # just the uvicorn stdout
#   ./scripts/watch_run.sh gpu       # rocm-smi every 2s in a loop
#   ./scripts/watch_run.sh jobs      # latest job JSONs as they update
#   ./scripts/watch_run.sh chat      # test the latest project's Try-It inference route
#   ./scripts/watch_run.sh ssh       # interactive shell into the container
#
# Set DROPLET=user@host to override.

set -euo pipefail

DROPLET="${DROPLET:-root@129.212.189.246}"
CONTAINER="${CONTAINER:-rocm-studio}"
MODE="${1:-all}"
PROMPT="${2:-What should users know from the uploaded files?}"
SSH_OPTS="${SSH_OPTS:--o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null}"

red()    { printf "\033[31m%s\033[0m\n" "$*"; }
green()  { printf "\033[32m%s\033[0m\n" "$*"; }
cyan()   { printf "\033[36m%s\033[0m\n" "$*"; }
dim()    { printf "\033[2m%s\033[0m\n" "$*"; }

case "$MODE" in
  logs)
    cyan "[watch] tailing container stdout (uvicorn) — Ctrl-C to stop"
    ssh $SSH_OPTS -t "$DROPLET" "docker logs -f --tail=200 $CONTAINER"
    ;;

  gpu)
    cyan "[watch] rocm-smi every 2s — Ctrl-C to stop"
    ssh $SSH_OPTS -t "$DROPLET" "watch -n 2 -d 'rocm-smi --showuse --showmemuse --showtemp --showpower 2>&1 | head -40'"
    ;;

  jobs)
    cyan "[watch] streaming job JSON updates from /root/amdhacks/projects"
    ssh $SSH_OPTS -t "$DROPLET" "
      cd /root/amdhacks/projects 2>/dev/null || { echo 'no projects yet'; exit 0; }
      latest_proj=\$(ls -t | head -1)
      echo '[watch] watching project '\$latest_proj
      while true; do
        clear
        echo '=== project: '\$latest_proj' ==='
        for j in \$latest_proj/logs/job_*.json; do
          [ -f \"\$j\" ] || continue
          echo
          echo '--- '\$(basename \$j)' ---'
          python3 -c \"import json,sys; d=json.load(open('\$j')); print(f\\\"status={d['status']} kind={d['kind']} updated={d['updated_at']}\\\"); print('message:', d.get('message','')); err=d.get('error'); print('ERROR:', err) if err else None; print(); print('--- last 12 log lines ---'); [print(' ', l) for l in d.get('logs',[])[-12:]]\"
        done
        sleep 2
      done
    "
    ;;

  ssh)
    cyan "[watch] entering container; type 'exit' to leave"
    ssh $SSH_OPTS -t "$DROPLET" "docker exec -it $CONTAINER bash"
    ;;

  chat)
    cyan "[watch] testing latest project inference endpoint"
    ssh $SSH_OPTS -t "$DROPLET" "docker exec -i $CONTAINER python - '$PROMPT' <<'PY'
import json
import sys
import urllib.request
from pathlib import Path

prompt = sys.argv[1]
projects = sorted(Path('/workspace/amdhacks/projects').glob('proj_*/project.json'), key=lambda p: p.stat().st_mtime, reverse=True)
project = None
for candidate in projects:
    data = json.loads(candidate.read_text())
    if data.get('training_runs'):
        project = data
        break
if project is None:
    raise SystemExit('no trained projects yet')
project_id = project['project_id']
payload = json.dumps({
    'prompt': prompt,
    'max_new_tokens': 128,
    'temperature': 0.2,
}).encode()
request = urllib.request.Request(
    f'http://127.0.0.1:8080/projects/{project_id}/inference',
    data=payload,
    headers={'Content-Type': 'application/json'},
)
try:
    with urllib.request.urlopen(request, timeout=600) as response:
        print(response.read().decode())
except urllib.error.HTTPError as exc:
    print(exc.read().decode(), file=sys.stderr)
    raise
PY"
    ;;

  health)
    cyan "[watch] health snapshot"
    curl -sS "https://rocm-studio.129-212-189-246.nip.io/api/health"
    echo
    curl -sS "https://rocm-studio.129-212-189-246.nip.io/api/preflight" | python3 -m json.tool
    ;;

  all|"")
    cyan "[watch] split-pane mode requires tmux. Falling back to logs only."
    cyan "[watch]  tip: open three terminals and run: ./scripts/watch_run.sh {logs,gpu,jobs}"
    echo
    if command -v tmux >/dev/null 2>&1; then
      SESSION="rocm-studio-watch"
      tmux kill-session -t "$SESSION" 2>/dev/null || true
      tmux new-session  -d -s "$SESSION" "$0 logs"
      tmux split-window -h -t "$SESSION" "$0 gpu"
      tmux split-window -v -t "$SESSION" "$0 jobs"
      tmux select-layout -t "$SESSION" tiled
      tmux attach -t "$SESSION"
    else
      "$0" logs
    fi
    ;;

  *)
    red "unknown mode: $MODE"
    grep '^#' "$0" | head -12
    exit 2
    ;;
esac
