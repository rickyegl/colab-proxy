#!/usr/bin/env bash
# On a Colab CPU runtime, for a trainer comparison from scratch: install, check, build the bank,
# start a detached runner that trains ALGO (ppo: train.py; fawr or turbo: /content/xfer/trainer.py,
# run with train/ on the path) for MIN minutes, scores val (3 tries) and train (2 tries) levels,
# then touches ALL_DONE.
set -e
ROM="$1"; MIN="$2"; ALGO="$3"
mkdir -p /content/mariomax /content/roms /content/runs
tar -xzf /content/xfer/mm.tgz -C /content/mariomax
cp "$ROM" /content/roms/smw.sfc
cd /content/mariomax
pip install -q -e snes/super-mario-world -e suite 2>&1 | grep -vi notice || true
export SMW_ROM=/content/roms/smw.sfc MARIOMAX_CACHE=/content/mmcache
echo "$ALGO cpus: $(nproc) ($(grep -m1 "model name" /proc/cpuinfo | cut -d: -f2 | xargs))"; free -g | head -2
python -c "import mariomax_suite as s; e=s.make_env('smw', obs_type='features'); e.close(); print('env ok')"
cd train
N=$(nproc)
[ -f /content/runs/bank_smw_train.pkl ] || python build_state_bank.py --out /content/runs/bank_smw_train.pkl --procs "$N" | tail -n 1
BANK=/content/runs/bank_smw_train.pkl
cat > /content/runs/run_trainer.py <<'PY'
import sys, runpy
sys.path.insert(0, "/content/mariomax/train")
sys.argv = ["trainer.py"] + sys.argv[1:]
runpy.run_path("/content/xfer/trainer.py", run_name="__main__")
PY
case "$ALGO" in
  ppo)   CMD="python train.py --out /content/runs/smw --envs 48 --workers $N --steps 64 --minibatches 8 --no-amp --total 1e9 --minutes $MIN --ckpt-every 300 --seed 0 --state-bank $BANK" ;;
  fawr)  CMD="python /content/runs/run_trainer.py --out /content/runs/smw --total 1e12 --minutes $MIN --ckpt-every 300 --seed 0" ;;
  turbo) CMD="python /content/runs/run_trainer.py --out /content/runs/smw --arch fast --workers $N --total 1e9 --minutes $MIN --ckpt-every 300 --seed 0 --state-bank $BANK" ;;
  *) echo "unknown ALGO $ALGO"; exit 2 ;;
esac
echo "$ALGO command: $CMD"
cat > /content/runs/runner.sh <<RUN
cd /content/mariomax/train
export SMW_ROM=$SMW_ROM MARIOMAX_CACHE=$MARIOMAX_CACHE
$CMD > /content/runs/train.log 2>&1
echo "training exited \$? at \$(date -u +%T)" >> /content/runs/train.log
python eval.py --ckpt /content/runs/smw/last.pt --split val --episodes 3 --procs $N --out /content/runs/eval_val.json > /content/runs/eval.log 2>&1
python eval.py --ckpt /content/runs/smw/last.pt --split train --episodes 2 --procs $N --out /content/runs/eval_train.json >> /content/runs/eval.log 2>&1
touch /content/runs/ALL_DONE
RUN
setsid nohup bash /content/runs/runner.sh > /content/runs/runner.log 2>&1 < /dev/null &
echo "$ALGO started for $MIN minutes"
sleep 60; tail -n 3 /content/runs/train.log
