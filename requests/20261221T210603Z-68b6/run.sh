# Long training on a Colab CPU runtime, watched by a chain of requests.
# Part 1 (FIRST=1) starts the runtime and the detached runner (cpu_setup.sh). Every part checks the
# runtime every 5 minutes, posts progress and a backup (checkpoint + logs) to branch progress/smw-cpu
# about every 15 minutes. After WINDOW minutes it exits leaving the runtime training only if a
# next part (the same script with FIRST=0) is already queued; otherwise, or when the runner is done
# (ALL_DONE), at HARD_STOP or at the units cap, it saves the results, scores the agent if needed and
# stops the runtime, so the runtime is never left unwatched. Queue each next part while the
# previous one runs (one request may wait at a time).
set -u
LEG=1; FIRST=1
WINDOW=335                     # minutes this part watches before handing over
MIN=295                        # training minutes (runner on the runtime)
TRAINER=turbo                    # ppo (train.py) or turbo (train_turbo.py)
HARD_STOP=0                    # epoch seconds: runtime stopped by then whatever happens (0: set by part 1)
BASE_BALANCE=112.54; UNITS_CAP=4    # no more spending once BASE_BALANCE - balance >= UNITS_CAP
S=cpu                          # session name
START=$(date +%s)
root="$(git rev-parse --show-toplevel)"; here="$(pwd)"
[ "$HARD_STOP" = 0 ] && HARD_STOP=$(( START + (MIN + 48) * 60 ))
stop_requested() {  # stop switch: branch control/stop with a file STOP holding "all" or this request's id
  git -C "$root" fetch -q --depth=1 origin refs/heads/control/stop 2>/dev/null || return 1
  git -C "$root" show FETCH_HEAD:STOP 2>/dev/null | grep -q -x -e all -e "${REQ_ID:-none}"
}
rs() { timeout 120 colab ssh -s "$S" -- "$1" </dev/null; }
balance() { colab usage 2>/dev/null | sed -n 's/^Current balance: \([0-9.]*\).*/\1/p'; }
over_cap() { [ "$UNITS_CAP" = 0 ] && return 1; local b; b=$(balance); [ -z "$b" ] && return 1
  python3 -c "import sys; sys.exit(0 if $BASE_BALANCE-$b >= $UNITS_CAP or $b < 3 else 1)"; }
post() {  # $1 = file to publish as progress.txt on branch progress/smw-cpu
  local wt; wt="$(mktemp -d)/wt"
  git -C "$root" worktree add -q --detach "$wt" && (
    cd "$wt" && git checkout -q --orphan "p$RANDOM" && git rm -rq --cached . && git clean -fdxq &&
    cp "$here/$1" progress.txt && { [ ! -f "$here/backup.tgz" ] || cp "$here/backup.tgz" backup.tgz; } && git add -A && git commit -qm "progress $(date -u +%T)" &&
    git push -q -f origin HEAD:refs/heads/progress/smw-cpu ) || echo "progress push failed"
  git -C "$root" worktree remove --force "$wt" 2>/dev/null || true
}
backup() {
  rs 'rm -rf /tmp/bk && mkdir -p /tmp/bk && cd /content/runs/smw && cp last.pt log.csv episodes.csv config.json /tmp/bk/ && tar -czf /content/backup.tgz -C /tmp/bk .' >/dev/null &&
  timeout 300 colab download -s "$S" /content/backup.tgz backup.tgz.dl && mv backup.tgz.dl backup.tgz || echo "backup failed"
}
finish() {  # $1 = why; save results, score if not done, stop the runtime
  echo "finishing ($1) at $(date -u +%T)"
  if ! rs 'test -f /content/runs/ALL_DONE'; then
    rs 'pkill -INT -f "train[.]py --out"; sleep 60; pkill -9 -f "train[.]py --out"; pkill -f "runner[.]sh"; true'
    left=$(( HARD_STOP - $(date +%s) - 300 ))
    if [ "$left" -gt 900 ]; then
      rs "cd /content/mariomax/train && SMW_ROM=/content/roms/smw.sfc MARIOMAX_CACHE=/content/mmcache timeout $(( left - 300 )) python eval.py --ckpt /content/runs/smw/last.pt --split val --episodes 3 --procs \$(nproc) --out /content/runs/eval_val.json > /content/runs/eval.log 2>&1; tail -n 2 /content/runs/eval.log" || true
    fi
  fi
  rs 'cd /content/runs && tar -czf /content/res.tgz train.log runner.log smw/log.csv smw/episodes.csv smw/config.json smw/last.pt $(ls eval_val.json eval.log 2>/dev/null) && ls -la /content/res.tgz'
  timeout 600 colab download -s "$S" /content/res.tgz "$OUT/res.tgz"
  timeout 120 colab download -s "$S" /content/runs/eval_val.json "$OUT/eval_val.json" 2>/dev/null || true
  { echo "FINISHED ($1)"; cat p.txt 2>/dev/null; echo "EVAL"; head -c 600 "$OUT/eval_val.json" 2>/dev/null; } > p.txt.f && mv p.txt.f p.txt
  stopped=1; echo "stopping runtime at $(date -u +%T)"; colab stop -s "$S"; colab sessions; colab usage
  post p.txt; ls -la "$OUT"; exit 0
}
next_queued() {  # is a later request (the next part) waiting in the queue?
  local ids id
  git -C "$root" fetch -q --depth=1 origin main 2>/dev/null || return 1
  ids=$(git -C "$root" ls-tree --name-only FETCH_HEAD requests/ | xargs -r -n1 basename)
  git -C "$root" fetch -q --depth=1 origin outbox 2>/dev/null || return 1
  for id in $ids; do
    [[ "$id" > "${REQ_ID:-}" ]] || continue
    git -C "$root" cat-file -e "FETCH_HEAD:results/$id/status" 2>/dev/null && continue
    echo "next part queued: $id"; return 0
  done
  return 1
}
stopped=0
trap 'exit 1' TERM INT
trap '[ "$stopped" = 1 ] || [ "${handed:-0}" = 1 ] || { echo "unexpected exit: stopping runtime"; colab stop -s "$S"; colab usage; }' EXIT

stop_requested && { echo "stop requested before start"; [ "$FIRST" = 1 ] && { handed=1; exit 0; }; }
echo "part $LEG (first=$FIRST), hard stop at $(date -u -d @$HARD_STOP +%FT%TZ)"
colab sessions
if [ "$FIRST" = 1 ]; then
  over_cap && { echo "units cap reached before start"; handed=1; exit 10; }
  mkdir -p rom && unzip -q -o "$root/roms/Super Mario World (USA).zip" -d rom
  colab stop -s "$S" 2>/dev/null || true
  colab new -s "$S" --high-mem || { handed=1; exit 4; }
  colab ssh -s "$S" -- 'mkdir -p /content/xfer' </dev/null
  colab upload -s "$S" mm.tgz /content/xfer/mm.tgz || exit 5
  colab upload -s "$S" setup.sh /content/xfer/setup.sh || exit 5
  colab upload -s "$S" resume.tgz /content/xfer/resume.tgz || exit 5
  colab upload -s "$S" "rom/Super Mario World (USA).sfc" /content/xfer/smw.sfc || exit 5
  timeout 1200 colab ssh -s "$S" -- "bash /content/xfer/setup.sh /content/xfer/smw.sfc $MIN 0 $TRAINER" </dev/null || { echo SETUP_FAILED; exit 6; }
  colab usage
else
  rs 'echo runtime ok; ls /content/runs' || { sleep 60; rs 'echo runtime ok'; } || { echo "runtime unreachable"; exit 3; }
fi
fails=0; last_post=0; last_cap=$START
while :; do
  now=$(date +%s)
  rs 'if [ -f /content/runs/ALL_DONE ]; then echo ALL_DONE; elif pgrep -f "train[.]py --out" >/dev/null; then echo TRAINING; else echo SCORING; fi
      echo "at $(date -u +%T) UTC"; head -n 1 /content/runs/smw/log.csv; tail -n 3 /content/runs/smw/log.csv; tail -n 2 /content/runs/train.log' > p.txt 2>/dev/null
  if grep -q '^ALL_DONE' p.txt; then backup; finish "runner done"
  elif grep -q -e '^TRAINING' -e '^SCORING' p.txt; then fails=0
  else fails=$((fails+1)); echo "ssh failed ($fails)"; [ $fails -ge 4 ] && { echo "runtime unreachable"; exit 3; }
  fi
  if [ $((now - last_post)) -ge 870 ] && [ $fails -eq 0 ]; then backup; post p.txt; last_post=$now; tail -n 2 p.txt; fi
  if [ $((now - last_cap)) -ge 900 ]; then last_cap=$now; over_cap && finish "units cap"; fi
  [ "$now" -ge $(( HARD_STOP - 900 )) ] && finish "hard stop"
  stop_requested && finish "stop requested"
  if [ "$now" -ge $(( START + WINDOW * 60 )) ]; then
    if next_queued; then handed=1; echo "part $LEG done, runtime left training for the next part"; colab usage; exit 0; fi
    finish "no next part queued"
  fi
  sleep 300
done
