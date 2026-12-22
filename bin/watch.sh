#!/usr/bin/env bash
# Called by the watch workflow, again and again (LOOP_MIN minutes in all, every EVERY seconds; once when LOOP_MIN is unset).
# For every watch/<session>.conf on main:
#   STATUS   shell command on the runtime whose output is published as progress.txt
#   BACKUP   paths on the runtime packed into backup.tgz every time (keep it small)
#   BIG      paths packed into big.tgz about every three hours (checkpoints; split into parts above 95 MB)
#   DONE     file on the runtime that says the job is finished
#   STOP_AT  epoch seconds after which the runtime is stopped whatever happens
# Results go to the branch progress/<session>, always one commit.
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; repo="$(dirname "$here")"; py="$HOME/colab-venv/bin/python"
git config --global user.name "github-actions[bot]"; git config --global user.email "41898282+github-actions[bot]@users.noreply.github.com"
cd "$repo"
publish() {  # the folder $d becomes the branch progress/$S, as one commit
  wt="$tmp/wt-$S-$RANDOM"; git worktree add -q --detach "$wt" && ( cd "$wt" && git checkout -q --orphan "p-$S-$RANDOM" && git rm -rq --cached . && git clean -fdxq && cp -r "$d"/. . && git add -A && git commit -qm "progress $S $(date -u +%T)" && git push -q -f origin "HEAD:refs/heads/progress/$S" ) || { echo "$S: could not publish progress"; return 1; }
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
  d="$tmp/$S"; mkdir -p "$d"; now="$(date +%s)"; why=""; lost=""
  if git fetch -q --depth=1 origin "refs/heads/progress/$S" 2>/dev/null; then git archive FETCH_HEAD | tar -x -C "$d"; fi
  if rs "$STATUS" > "$d/status.new" 2>/dev/null; then ok=1; else ok=0; fi
  { echo "checked $(date -u +%FT%TZ)"; echo "$usage"; if [ $ok = 1 ]; then cat "$d/status.new"; else echo "the runtime did not answer"; fi; } > "$d/progress.txt"; rm -f "$d/status.new"
  [ $ok = 1 ] && rs "test -f $DONE" && why="done"
  [ "$STOP_AT" -gt 0 ] && [ "$now" -ge "$STOP_AT" ] && why="${why:-time is up}"
  # pack $1 into the file $2, or into parts $2.part-aa, -ab... when it is too large for one file on GitHub (put together again with cat)
  grab() { local f="$2" n; T=1200 rs "tar -czf - $1 2>/dev/null; true" > "$f.new" && [ -s "$f.new" ] && tar -tzf "$f.new" >/dev/null 2>&1 || { rm -f "$f.new"; echo "$S: could not refresh $(basename "$f")"; return 1; }
    n="$(stat -c %s "$f.new")"; [ "$n" -lt 900000000 ] || { rm -f "$f.new"; echo "$S: $(basename "$f") is too large ($n bytes)"; return 1; }
    "$py" -I "$here/redact.py" check "$f.new" </dev/null || { rm -f "$f.new"; echo "$S: $(basename "$f") holds a token, not published"; return 1; }  # before splitting, which would hide it
    rm -f "$f" "$f".part-*; if [ "$n" -lt 95000000 ]; then mv "$f.new" "$f"; else split -b 90000000 "$f.new" "$f.part-" && rm -f "$f.new"; fi; }
  if [ $ok = 1 ]; then
    [ -n "$BACKUP" ] && { grab "$BACKUP" "$d/backup.tgz" || lost=1; }
    last="$(cat "$d/big.at" 2>/dev/null || echo 0)"
    if [ -n "$BIG" ] && { [ -n "$why" ] || [ ! -f "$d/big.at" ] || [ $((now - last)) -ge 10000 ]; }; then grab "$BIG" "$d/big.tgz" && echo "$now" > "$d/big.at" || lost=1; fi
  fi
  # a finished runtime stays up while its last backup is missing, until its time is up
  if [ "$why" = done ] && [ -n "$lost" ]; then echo "NOT STOPPED: the job is done but its last backup failed; trying again next time" | tee -a "$d/progress.txt"; why=""; fi
  [ -n "$why" ] && echo "stopping ($why)" >> "$d/progress.txt"
  find "$d" -name '*.txt' -print0 | xargs -0 -r "$py" -I "$here/redact.py" files
  if ! find "$d" -name '*.tgz' -print0 | xargs -0 -r "$py" -I "$here/redact.py" check; then echo "$S: a backup holds a token, not published"; rm -f "$d"/*.tgz "$d"/*.tgz.part-*; fi
  if publish; then  # only a runtime whose results are safe is stopped, unless its time is up
    if [ -n "$why" ]; then colab stop -s "$S" </dev/null 2>&1 | tee -a "$d/progress.txt"; "$py" -I "$here/redact.py" files "$d/progress.txt" </dev/null; publish; fi
  elif [ -n "$why" ] && [ "$why" != done ]; then colab stop -s "$S" </dev/null; fi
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
