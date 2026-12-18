# Watches the SMW run on L4 'l4' and stops the L4 when training ends, by 19:22 UTC at the latest.
set -u
STOP_BY=$(date -u -d '2026-12-18 19:22' +%s)     # L4 stopped by then, whatever happens
KILL_AT=$(date -u -d '2026-12-18 19:08' +%s)     # training ends ~19:11; cut it here if still going
stop_l4() { echo "stopping l4 at $(date -u +%T)"; colab stop -s l4; colab sessions; colab usage; }
trap stop_l4 EXIT
trap "exit 1" TERM INT
rs() { timeout 120 colab ssh -s l4 -- "$1" </dev/null; }
fails=0
while :; do
  now=$(date +%s)
  st=$(rs 'if pgrep -f "python3 train.py" >/dev/null; then echo RUNNING; else echo DONE; fi; tail -n 1 /content/runs/train.log' 2>/dev/null)
  if echo "$st" | grep -q '^RUNNING'; then fails=0
  elif echo "$st" | grep -q '^DONE'; then echo "training finished at $(date -u +%T)"; break
  else fails=$((fails+1)); echo "ssh failed ($fails) at $(date -u +%T)"; [ $fails -ge 4 ] && { echo "L4 unreachable"; exit 3; }
  fi
  echo "$(date -u +%T) $st" | tail -n 1
  if [ "$now" -ge "$KILL_AT" ]; then
    echo "past 19:08, asking training to stop"
    rs 'pkill -INT -f "python3 train.py"; sleep 45; pkill -9 -f "python3 train.py"; true'
    break
  fi
  sleep 300
done
rs 'cd /content/runs && tar -czf /content/res.tgz train.log smw-l4/log.csv smw-l4/episodes.csv smw-l4/config.json smw-l4/last.pt && ls -la /content/res.tgz'
timeout 300 colab download -s l4 /content/res.tgz "$OUT/res.tgz"
left=$(( STOP_BY - $(date +%s) - 120 ))
if [ "$left" -gt 120 ]; then
  rs "cd /content/mariomax/train && SMW_ROM=/content/roms/smw.sfc MARIOMAX_CACHE=/content/mmcache timeout $left python eval.py --ckpt /content/runs/smw-l4/last.pt --split val --episodes 3 --procs 12 --out /content/runs/eval_val.json 2>&1 | tail -n 3"
  timeout 120 colab download -s l4 /content/runs/eval_val.json "$OUT/eval_val.json"
fi
ls -la "$OUT"
