#!/usr/bin/env bash
# Called by the watch workflow, again and again (LOOP_MIN minutes in all, every EVERY seconds; once when LOOP_MIN is unset).
# For every watch/<session>.conf on main:
#   STATUS   shell command on the runtime whose output is published as progress.txt
#   BACKUP   paths on the runtime packed into backup.tgz every time (keep it small)
#   BIG      paths packed into big.tgz about every three hours (checkpoints; under 95 MB)
#   DONE     file on the runtime that says the job is finished
#   STOP_AT  epoch seconds after which the runtime is stopped whatever happens
# Results go to the branch progress/<session>, always one commit.
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; repo="$(dirname "$here")"; py="$HOME/colab-venv/bin/python"
git config --global user.name "github-actions[bot]"; git config --global user.email "41898282+github-actions[bot]@users.noreply.github.com"
cd "$repo"
publish() {  # the folder $d becomes the branch progress/$S, as one commit
  wt="$tmp/wt-$S"; git worktree add -q --detach "$wt" && ( cd "$wt" && git checkout -q --orphan "p-$S-$RANDOM" && git rm -rq --cached . && git clean -fdxq && cp -r "$d"/. . && git add -A && git commit -qm "progress $S $(date -u +%T)" && git push -q -f origin "HEAD:refs/heads/progress/$S" ) || echo "$S: could not publish progress"
}
round() {
tmp="$(mktemp -d)"; watched=0
if git fetch -q --depth=1 origin outbox 2>/dev/null; then git show FETCH_HEAD:state/sessions.json > "$tmp/sessions.json" 2>/dev/null || echo '{}' > "$tmp/sessions.json"; else echo '{}' > "$tmp/sessions.json"; fi
"$py" -I "$here/state.py" load "$tmp/sessions.json" </dev/null
live="$(colab sessions 2>&1)"; echo "$live" | "$py" -I "$here/redact.py" stream
if ! grep -q '^\[' <<<"$live"; then echo "could not list the runtimes, trying again next time"; watched=1; return; fi
usage="$(colab usage 2>&1)"
for conf in watch/*.conf; do
  S="$(basename "$conf" .conf)"; ( set -u; . "$conf" ) >/dev/null 2>&1 || { echo "$S: its conf has an error, skipped"; continue; }
  STATUS="uptime"; BACKUP=""; BIG=""; DONE="/nonexistent"; STOP_AT=0; . "$conf"
  if ! grep -q "^\[$S\]" <<<"$live"; then
    echo "$S: not running"; d="$tmp/$S"; mkdir -p "$d"
    if git fetch -q --depth=1 origin "refs/heads/progress/$S" 2>/dev/null; then git archive FETCH_HEAD | tar -x -C "$d"; if ! grep -qE "^(NOT RUNNING|stopping)" "$d/progress.txt" 2>/dev/null; then sed -i "1i NOT RUNNING at $(date -u +%FT%TZ): Colab no longer lists this runtime. Last report below." "$d/progress.txt"; publish; fi; fi
    continue
  fi; watched=$((watched + 1))
  rs() { timeout "${T:-120}" colab ssh -s "$S" -- "$1" </dev/null; }
  d="$tmp/$S"; mkdir -p "$d"; now="$(date +%s)"; why=""
  if git fetch -q --depth=1 origin "refs/heads/progress/$S" 2>/dev/null; then git archive FETCH_HEAD | tar -x -C "$d"; fi
  if rs "$STATUS" > "$d/status.new" 2>/dev/null; then ok=1; else ok=0; fi
  { echo "checked $(date -u +%FT%TZ)"; echo "$usage"; if [ $ok = 1 ]; then cat "$d/status.new"; else echo "the runtime did not answer"; fi; } > "$d/progress.txt"; rm -f "$d/status.new"
  [ $ok = 1 ] && rs "test -f $DONE" && why="done"
  [ "$STOP_AT" -gt 0 ] && [ "$now" -ge "$STOP_AT" ] && why="${why:-time is up}"
  grab() { T=600 rs "tar -czf - $1 2>/dev/null; true" > "$2.new" && [ -s "$2.new" ] && tar -tzf "$2.new" >/dev/null 2>&1 && [ "$(stat -c %s "$2.new")" -lt 95000000 ] && mv "$2.new" "$2" || { rm -f "$2.new"; echo "$S: could not refresh $(basename "$2")"; return 1; }; }
  if [ $ok = 1 ]; then
    [ -n "$BACKUP" ] && grab "$BACKUP" "$d/backup.tgz"
    last="$(cat "$d/big.at" 2>/dev/null || echo 0)"
    if [ -n "$BIG" ] && { [ -n "$why" ] || [ ! -f "$d/big.tgz" ] || [ $((now - last)) -ge 10000 ]; }; then grab "$BIG" "$d/big.tgz" && echo "$now" > "$d/big.at"; fi
  fi
  if [ -n "$why" ]; then echo "stopping ($why)" | tee -a "$d/progress.txt"; colab stop -s "$S" 2>&1 | tee -a "$d/progress.txt"; fi
  find "$d" -name '*.txt' -print0 | xargs -0 -r "$py" -I "$here/redact.py" files
  if ! find "$d" -name '*.tgz' -print0 | xargs -0 -r "$py" -I "$here/redact.py" check; then echo "$S: a backup holds a token, not published"; rm -f "$d"/*.tgz; fi
  publish
  tail -n 6 "$d/progress.txt"
done
rm -rf "$tmp"; git worktree prune
}
end=$(( $(date +%s) + ${LOOP_MIN:-0} * 60 ))
while true; do
  echo "== $(date -u +%T)"; round
  [ "$watched" = 0 ] && { echo "nothing left to watch"; echo none > "${RUNNER_TEMP:-/tmp}/watch-over"; break; }
  [ $(( $(date +%s) + ${EVERY:-900} )) -ge "$end" ] && break
  sleep "${EVERY:-900}"
done
