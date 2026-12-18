#!/usr/bin/env bash
# Runs even when the job fails or is cancelled: any request this run started
# but did not finish is marked interrupted, so nobody waits on it forever.
# It is not run again.
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
outbox="${RUNNER_TEMP:-/tmp}/outbox"
ids="${RUNNER_TEMP:-/tmp}/started-ids"
[ -d "$outbox" ] && [ -f "$ids" ] || exit 0
cd "$outbox"
changed=0
while IFS= read -r id; do
  [ -n "$id" ] || continue
  if [ ! -f "results/$id/exit_code" ]; then
    mkdir -p "results/$id"
    echo "interrupted at $(date -u +%FT%TZ) in Actions run ${GITHUB_RUN_ID:-?}" > "results/$id/status"
    echo "interrupted" > "results/$id/exit_code"
    [ -f "${RUNNER_TEMP:-/tmp}/work/$id/output.log" ] && \
      "$HOME/colab-venv/bin/python" -I "$here/redact.py" files "${RUNNER_TEMP:-/tmp}/work/$id/output.log" && \
      cp "${RUNNER_TEMP:-/tmp}/work/$id/output.log" "results/$id/output.log"
    changed=1
  fi
done < "$ids"
[ -x "$HOME/colab-venv/bin/python" ] && "$HOME/colab-venv/bin/python" -I "$here/state.py" save state/sessions.json || true
git add -A
git diff --cached --quiet && exit 0
git commit -qm "mark interrupted requests"
for i in 1 2 3; do git push -q origin outbox && exit 0; git pull -q --rebase origin outbox || true; sleep 2; done
