# Two trainers from scratch on two Colab CPU High-RAM runtimes at once (sessions cmp-<algo>).
# Progress and backups every 15 minutes to branch progress/smw-cmp; each runtime is stopped once
# its runner is done (ALL_DONE), and both by KILL_AT whatever happens.
# Stop switch: push a branch control/stop whose file STOP holds "all" or this request's id
# (REQ_ID); within 5 minutes the job saves what it has, stops both runtimes and exits.
set -u
MIN=270
START=$(date +%s); KILL_AT=$(( START + (MIN + 55) * 60 )); STOP_BY=$(( START + (MIN + 63) * 60 ))
root="$(git rev-parse --show-toplevel)"; here="$(pwd)"
ALGOS="ppo turbo"
rs() { timeout 120 colab ssh -s "cmp-$1" -- "$2" </dev/null; }
declare -A done_; for a in $ALGOS; do done_[$a]=0; done
stop_all() { for a in $ALGOS; do [ "${done_[$a]}" = 1 ] || colab stop -s "cmp-$a"; done; colab sessions; colab usage; }
trap 'exit 1' TERM INT
trap stop_all EXIT
stop_requested() {
  git -C "$root" fetch -q --depth=1 origin refs/heads/control/stop 2>/dev/null || return 1
  git -C "$root" show FETCH_HEAD:STOP 2>/dev/null | grep -q -x -e all -e "${REQ_ID:-none}"
}
post() {
  local wt; wt="$(mktemp -d)/wt"
  git -C "$root" worktree add -q --detach "$wt" && (
    cd "$wt" && git checkout -q --orphan "p$RANDOM" && git rm -rq --cached . && git clean -fdxq &&
    cat "$here"/p_*.txt > progress.txt; cp "$here"/backup_*.tgz . 2>/dev/null; git add -A && git commit -qm "progress $(date -u +%T)" &&
    git push -q -f origin HEAD:refs/heads/progress/smw-cmp ) || echo "progress push failed"
  git -C "$root" worktree remove --force "$wt" 2>/dev/null || true
}
backup() { rs "$1" 'rm -rf /tmp/bk && mkdir -p /tmp/bk && cd /content/runs/smw && cp last.pt log.csv config.json /tmp/bk/ && tar -czf /content/backup.tgz -C /tmp/bk .' >/dev/null &&
  timeout 300 colab download -s "cmp-$1" /content/backup.tgz "backup_$1.tgz" || echo "backup $1 failed"; }
finish() {  # $1 algo
  local a=$1
  rs $a 'pkill -INT -f "train[.]py|run_trainer[.]py"; sleep 30; pkill -9 -f "train[.]py|run_trainer[.]py|eval[.]py|runner[.]sh"; true' >/dev/null
  rs $a 'cd /content/runs && tar -czf /content/res.tgz train.log runner.log $(ls eval.log eval_val.json eval_train.json 2>/dev/null) smw/log.csv smw/config.json smw/last.pt $(ls smw/episodes.csv 2>/dev/null) && ls -la /content/res.tgz'
  timeout 600 colab download -s "cmp-$a" /content/res.tgz "$OUT/res_$a.tgz"
  colab stop -s "cmp-$a"; done_[$a]=1; echo "$a finished and stopped at $(date -u +%T)"
}
stop_requested && { echo "stop requested before start"; exit 0; }
mkdir -p rom && unzip -q -o "$root/roms/Super Mario World (USA).zip" -d rom
colab sessions
for s in cmp-ppo cmp-fawr cmp-turbo; do colab stop -s "$s" 2>/dev/null || true; done   # leftovers of earlier tests
colab usage
for a in $ALGOS; do
  colab stop -s "cmp-$a" 2>/dev/null || true
  colab new -s "cmp-$a" --high-mem || exit 4
  colab ssh -s "cmp-$a" -- 'mkdir -p /content/xfer' </dev/null
  colab upload -s "cmp-$a" mm.tgz /content/xfer/mm.tgz || exit 5
  colab upload -s "cmp-$a" setup.sh /content/xfer/setup.sh || exit 5
  colab upload -s "cmp-$a" "rom/Super Mario World (USA).sfc" /content/xfer/smw.sfc || exit 5
  [ -f "trainer_$a.py" ] && { colab upload -s "cmp-$a" "trainer_$a.py" /content/xfer/trainer.py || exit 5; }
  timeout 1200 colab ssh -s "cmp-$a" -- "bash /content/xfer/setup.sh /content/xfer/smw.sfc $MIN $a" </dev/null || { echo "SETUP_FAILED $a"; exit 6; }
done
colab usage
last_post=0
while :; do
  now=$(date +%s); all=1
  for a in $ALGOS; do
    [ "${done_[$a]}" = 1 ] && continue; all=0
    rs $a "if [ -f /content/runs/ALL_DONE ]; then echo ALL_DONE; elif pgrep -f 'train[.]py --out|run_trainer[.]py' >/dev/null; then echo TRAINING; else echo SCORING; fi
      echo \"== $a at \$(date -u +%T) UTC\"; tail -n 2 /content/runs/train.log; cat /content/runs/eval_val.json 2>/dev/null | head -c 300" > p_$a.txt 2>/dev/null || echo "ssh $a failed" > p_$a.txt
    if grep -q '^ALL_DONE' p_$a.txt; then finish $a; fi
  done
  [ $all = 1 ] && break
  if [ $((now - last_post)) -ge 870 ]; then for a in $ALGOS; do [ "${done_[$a]}" = 1 ] || backup $a; done; post; last_post=$now; fi
  if stop_requested; then echo "stop requested at $(date -u +%T)"; for a in $ALGOS; do [ "${done_[$a]}" = 1 ] || finish $a; done; break; fi
  if [ "$now" -ge "$KILL_AT" ]; then echo "past deadline"; for a in $ALGOS; do [ "${done_[$a]}" = 1 ] || finish $a; done; break; fi
  sleep 300
done
post; ls -la "$OUT"
