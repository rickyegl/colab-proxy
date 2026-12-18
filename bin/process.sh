#!/usr/bin/env bash
# Runs every request under requests/ that has no result on the outbox branch
# yet (plus the typed-in script of a manual run), one at a time, and pushes
# each result to outbox/results/<id>/ as soon as it is done.
#
# A request is a folder requests/<id>/ holding run.sh and any files it needs.
# run.sh runs with bash on this runner, from its own folder, with `colab`
# signed in. Files it writes to "$OUT" come back with the result (up to
# MAX_FILE_MB each and MAX_TOTAL_MB in all). An optional file timeout_minutes
# sets its time limit (default 30).
#
# A request is never run twice: once a run has started it, it is left alone,
# even if that run was cut off.
set -uo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(dirname "$here")"
py="$HOME/colab-venv/bin/python"
outbox="${RUNNER_TEMP:-/tmp}/outbox"
MAX_FILE_MB=45
MAX_TOTAL_MB=90

git config --global user.name "github-actions[bot]"
git config --global user.email "41898282+github-actions[bot]@users.noreply.github.com"

# --- the outbox branch, checked out on its own ---
cd "$repo"
if git fetch -q --depth=1 origin outbox 2>/dev/null; then
  git worktree add -q -B outbox "$outbox" FETCH_HEAD
else
  git worktree add -q --detach "$outbox"
  (cd "$outbox" && git checkout -q --orphan outbox && git rm -rq --cached . && git clean -fdxq)
  printf '# outbox\n\nResults of requests, written by the colab workflow. See README.md on main.\n' > "$outbox/README.md"
fi
mkdir -p "$outbox/results" "$outbox/state"

push_outbox() {  # $1 = commit message
  (
    cd "$outbox"
    git add -A
    git diff --cached --quiet && exit 0
    git commit -qm "$1"
    for i in 1 2 3 4 5; do
      git push -q origin outbox && exit 0
      git pull -q --rebase origin outbox || true
      sleep $((i * 2))
    done
    echo "::error::could not push to the outbox branch"
    exit 1
  )
}

# --- carry the session list over from the last run ---
"$py" -I "$here/state.py" load "$outbox/state/sessions.json" </dev/null

# --- what to run ---
reqroot="$repo/requests"
pending=()
if [ -n "${DISPATCH_SCRIPT:-}" ]; then
  id="manual-$(date -u +%Y%m%dT%H%M%SZ)-run${GITHUB_RUN_ID:-0}"
  mkdir -p "${RUNNER_TEMP:-/tmp}/manual/$id"
  printf '%s\n' "$DISPATCH_SCRIPT" > "${RUNNER_TEMP:-/tmp}/manual/$id/run.sh"
  pending+=("${RUNNER_TEMP:-/tmp}/manual/$id")
fi
if [ -d "$reqroot" ]; then
  while IFS= read -r d; do
    id="$(basename "$d")"
    [ -f "$d/run.sh" ] || continue
    [ -e "$outbox/results/$id/status" ] && continue
    pending+=("$d")
  done < <(find "$reqroot" -mindepth 1 -maxdepth 1 -type d | sort)
fi
if [ ${#pending[@]} -eq 0 ]; then
  echo "Nothing to run."
  exit 0
fi

: > "${RUNNER_TEMP:-/tmp}/started-ids"
for d in "${pending[@]}"; do
  id="$(basename "$d")"
  res="$outbox/results/$id"
  mkdir -p "$res"
  echo "running since $(date -u +%FT%TZ) in Actions run ${GITHUB_RUN_ID:-?}" > "$res/status"
  echo "$id" >> "${RUNNER_TEMP:-/tmp}/started-ids"
  cp "$d/run.sh" "$res/run.sh"
  push_outbox "start $id"

  limit=30
  if [ -f "$d/timeout_minutes" ]; then
    limit="$(tr -dc '0-9' < "$d/timeout_minutes")"; limit="${limit:-30}"
  fi
  work="${RUNNER_TEMP:-/tmp}/work/$id"
  mkdir -p "$work/out"
  echo "::group::request $id (limit ${limit} min)"
  [ "${COLAB_PROXY_AUTH:-}" = ok ] || echo "[proxy] The COLAB_CLI_TOKEN secret is not set, so colab commands that need a sign-in will fail." | tee "$work/output.log"
  start=$(date +%s)
  (
    cd "$d"
    OUT="$work/out" REQ_ID="$id" timeout --kill-after=60 "${limit}m" bash ./run.sh </dev/null 2>&1
  ) | "$py" -I -u "$here/redact.py" stream | tee -a "$work/output.log"
  code=${PIPESTATUS[0]}
  echo "::endgroup::"
  [ "$code" = 124 ] && echo "[proxy] stopped: the request ran past its ${limit} minute limit" | tee -a "$work/output.log"
  echo "[proxy] exit code $code after $(( $(date +%s) - start ))s" | tee -a "$work/output.log"

  # result files: size limits, then redaction
  mkdir -p "$res/files"
  total=0
  while IFS= read -r -d '' f; do
    rel="${f#"$work/out/"}"
    size=$(stat -c %s "$f")
    if [ "$size" -gt $((MAX_FILE_MB * 1048576)) ] || [ $((total + size)) -gt $((MAX_TOTAL_MB * 1048576)) ]; then
      echo "[proxy] left out $rel ($size bytes): over the size limit" | tee -a "$work/output.log"
      continue
    fi
    total=$((total + size))
    mkdir -p "$res/files/$(dirname "$rel")"
    cp "$f" "$res/files/$rel"
  done < <(find "$work/out" -type f -print0 | sort -z)
  find "$res/files" -type f -print0 | xargs -0 -r "$py" -I "$here/redact.py" files
  "$py" -I "$here/redact.py" files "$work/output.log"
  cp "$work/output.log" "$res/output.log"
  echo "$code" > "$res/exit_code"
  echo "done at $(date -u +%FT%TZ), exit code $code" > "$res/status"
  "$py" -I "$here/state.py" save "$outbox/state/sessions.json"
  push_outbox "result $id (exit $code)"
done
