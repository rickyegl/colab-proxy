# New L4, start the SMW features run, post progress every 15 min to branch progress/smw-l4,
# and stop the L4 when training ends (hard stop at STOP_BY whatever happens).
set -u
START=$(date +%s)
GRACE=22; MIN=315                                   # training minutes (from the start of train.py)
EVAL=0                                    # 0: skip the validation score unless STOP_STEPS is reached
STOP_STEPS=222329856                              # stop training at this many env steps (0: only MIN)
PREV=""                                   # request id of the previous leg: resume from its result
BASE_BALANCE=134.86; UNITS_CAP=40               # with both set: no new L4 once BASE_BALANCE - balance + this leg > UNITS_CAP
STOP_BY=$(( START + (MIN+GRACE)*60 ))      # L4 stopped by then
KILL_AT=$(( START + (MIN+7)*60 ))
root="$(git rev-parse --show-toplevel)"; here="$(pwd)"
stop_l4() { echo "stopping l4 at $(date -u +%T)"; colab stop -s l4; colab sessions; colab usage; }
trap "exit 1" TERM INT
rs() { timeout 120 colab ssh -s l4 -- "$1" </dev/null; }
post() {  # $1 = file to publish as progress.txt on branch progress/smw-l4
  local wt; wt="$(mktemp -d)/wt"
  git -C "$root" worktree add -q --detach "$wt" && (
    cd "$wt" && git checkout -q --orphan "p$RANDOM" && git rm -rq --cached . && git clean -fdxq &&
    cp "$here/$1" progress.txt && { [ ! -f "$here/backup.tgz" ] || cp "$here/backup.tgz" backup.tgz; } && git add -A && git commit -qm "progress $(date -u +%T)" &&
    git push -q -f origin HEAD:refs/heads/progress/smw-l4 ) || echo "progress push failed"
  git -C "$root" worktree remove --force "$wt" 2>/dev/null || true
}
backup() {  # latest checkpoint and logs off the runtime -> ./backup.tgz (pushed with progress)
  # copy first: tar fails on files that change while it reads them, and the logs grow all the time
  rs 'rm -rf /tmp/bk && mkdir -p /tmp/bk && cd /content/runs/smw-l4 && cp last.pt log.csv episodes.csv config.json /tmp/bk/ && tar -czf /content/backup.tgz -C /tmp/bk .' >/dev/null &&
  timeout 300 colab download -s l4 /content/backup.tgz backup.tgz.dl && mv backup.tgz.dl backup.tgz || echo "backup failed"
}
if [ -n "$PREV" ]; then   # a later leg: only after the previous one ended normally and short of STOP_STEPS
  git -C "$root" fetch -q --depth=1 origin outbox || { echo "no outbox"; exit 7; }
  r="results/$PREV"
  code=$(git -C "$root" show "FETCH_HEAD:$r/exit_code" 2>/dev/null || echo none)
  git -C "$root" show "FETCH_HEAD:$r/output.log" > prev.log 2>/dev/null || true
  if [ "$code" != 0 ] || ! grep -q -e "training finished" -e "past deadline" prev.log; then
    echo "previous leg did not end normally (exit $code); not starting a new L4"; tail -n 20 prev.log; exit 8
  fi
  git -C "$root" show "FETCH_HEAD:$r/files/res.tgz" > prev.tgz && mkdir -p prev && tar -xzf prev.tgz -C prev &&
    tar -czf resume.tgz -C prev/smw-l4 last.pt log.csv episodes.csv config.json || { echo "no previous checkpoint"; exit 9; }
  done_steps=$(tail -n 1 prev/smw-l4/log.csv | cut -d, -f2)
  echo "previous leg ok at $done_steps steps"
  if [ "$STOP_STEPS" != 0 ] && [ "${done_steps%.*}" -ge "${STOP_STEPS%.*}" ]; then echo "target already reached; nothing to do"; exit 0; fi
fi
if [ "$UNITS_CAP" != 0 ]; then
  bal=$(colab usage 2>/dev/null | sed -n 's/^Current balance: \([0-9.]*\).*/\1/p')
  ok=$(python3 -c "b=float('${bal:-0}'); used=$BASE_BALANCE-b; leg=($MIN+20)/60*2.7; print(1 if b>0 and used+leg<=$UNITS_CAP else 0)")
  echo "balance $bal, used since start $(python3 -c "print(round($BASE_BALANCE-float('${bal:-0}'),2))")"
  [ "$ok" = 1 ] || { echo "this leg would go past the $UNITS_CAP-unit cap; not starting a new L4"; exit 10; }
fi
mkdir -p rom && unzip -q -o "$root/roms/Super Mario World (USA).zip" -d rom
colab sessions
colab stop -s l4 2>/dev/null || true      # in case an earlier job left one
colab new -s l4 --gpu L4 || exit $?
trap stop_l4 EXIT
colab ssh -s l4 -- 'mkdir -p /content/xfer' </dev/null
colab upload -s l4 mm.tgz /content/xfer/mm.tgz || exit 5
colab upload -s l4 setup.sh /content/xfer/setup.sh || exit 5
[ -f resume.tgz ] && { colab upload -s l4 resume.tgz /content/xfer/resume.tgz || exit 5; }
colab upload -s l4 "rom/Super Mario World (USA).sfc" /content/xfer/smw.sfc || exit 5
timeout 900 colab ssh -s l4 -- "bash /content/xfer/setup.sh /content/xfer/smw.sfc $MIN $STOP_STEPS" </dev/null || { echo SETUP_FAILED; exit 6; }  # setup runs past rs()s 2-minute limit
fails=0; last_post=0
while :; do
  now=$(date +%s)
  rs 'if pgrep -f "python3 train.py" >/dev/null; then echo RUNNING; else echo DONE; fi
      echo "at $(date -u +%T) UTC"; head -n 1 /content/runs/smw-l4/log.csv; tail -n 3 /content/runs/smw-l4/log.csv; tail -n 2 /content/runs/train.log' > p.txt 2>/dev/null
  if grep -q '^RUNNING' p.txt; then fails=0
  elif grep -q '^DONE' p.txt; then echo "training finished at $(date -u +%T)"; backup; post p.txt; break
  else fails=$((fails+1)); echo "ssh failed ($fails)"; [ $fails -ge 4 ] && { echo "L4 unreachable"; exit 3; }
  fi
  if [ $((now - last_post)) -ge 870 ] && [ $fails -eq 0 ]; then backup; post p.txt; last_post=$now; tail -n 2 p.txt; fi
  if [ "$now" -ge "$KILL_AT" ]; then
    echo "past deadline, stopping training"; rs 'pkill -INT -f "python3 train.py"; sleep 45; pkill -9 -f "python3 train.py"; true'; break
  fi
  sleep 300
done
rs 'cd /content/runs && tar -czf /content/res.tgz train.log smw-l4/log.csv smw-l4/episodes.csv smw-l4/config.json smw-l4/last.pt && ls -la /content/res.tgz'
timeout 300 colab download -s l4 /content/res.tgz "$OUT/res.tgz"
left=$(( STOP_BY - $(date +%s) - 120 ))
final=$(tar -xzOf "$OUT/res.tgz" smw-l4/log.csv 2>/dev/null | tail -n 1 | cut -d, -f2); echo "final steps ${final:-unknown}"
[ "$STOP_STEPS" != 0 ] && [ -n "$final" ] && [ "${final%.*}" -ge "${STOP_STEPS%.*}" ] && EVAL=1
if [ "$EVAL" = 1 ] && [ "$left" -gt 120 ]; then
  rs "cd /content/mariomax/train && SMW_ROM=/content/roms/smw.sfc MARIOMAX_CACHE=/content/mmcache timeout $left python eval.py --ckpt /content/runs/smw-l4/last.pt --split val --episodes 3 --procs 12 --out /content/runs/eval_val.json 2>&1 | tail -n 3"
  timeout 120 colab download -s l4 /content/runs/eval_val.json "$OUT/eval_val.json"
  { echo "EVAL"; cat "$OUT/eval_val.json" 2>/dev/null | head -c 600; } >> p.txt; post p.txt
fi
ls -la "$OUT"
