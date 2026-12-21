#!/usr/bin/env bash
# On a Colab CPU runtime: unpack MarioMax, install, check, build the start-state bank, then start
# a detached runner that trains for MIN minutes (or to STOP_STEPS), scores the agent on the
# validation levels and touches /content/runs/ALL_DONE. It keeps going while no job watches it.
set -e
ROM="$1"; MIN="${2:-900}"; STOP_STEPS="${3:-0}"; TRAINER="${4:-ppo}"   # ppo: train.py, turbo: train_turbo.py
mkdir -p /content/mariomax /content/roms /content/runs
tar -xzf /content/xfer/mm.tgz -C /content/mariomax
cp "$ROM" /content/roms/smw.sfc
cd /content/mariomax
pip install -q -e snes/super-mario-world -e suite 2>&1 | grep -vi notice || true
export SMW_ROM=/content/roms/smw.sfc MARIOMAX_CACHE=/content/mmcache
echo "cpus: $(nproc) ($(grep -m1 "model name" /proc/cpuinfo | cut -d: -f2 | xargs))"; free -g | head -2
python -c "import torch; print('torch', torch.__version__, torch.cuda.is_available())"
python -c "import mariomax_suite as s; e=s.make_env('smw', obs_type='features'); e.close(); print('env ok')"
if [ -f /content/xfer/resume.tgz ]; then mkdir -p /content/runs/smw && tar -xzf /content/xfer/resume.tgz -C /content/runs/smw && echo "resuming from backup: $(ls /content/runs/smw | xargs)"; fi
cd train
[ -f /content/runs/bank_smw_train.pkl ] || python build_state_bank.py --out /content/runs/bank_smw_train.pkl --procs "$(nproc)" | tail -n 1
N=$(nproc)
ENVS=$(( (48 + N - 1) / N * N ))          # 48 envs on 8 or 12 CPUs (a multiple of the workers)
STEPS=$(( 3072 / ENVS )); [ $(( ENVS * STEPS )) -eq 3072 ] || { ENVS=48; STEPS=64; }   # 3,072 samples per update, as run 3
cat > /content/runs/runner.sh <<RUN
cd /content/mariomax/train
export SMW_ROM=$SMW_ROM MARIOMAX_CACHE=$MARIOMAX_CACHE
$( [ "$TRAINER" = turbo ] && echo "python train_turbo.py --out /content/runs/smw --envs $ENVS --workers $N --steps $STEPS --no-amp" || echo "python train.py --out /content/runs/smw --envs $ENVS --workers $N --steps $STEPS --minibatches 8 --no-amp" ) \\
  --total 1e9 --minutes $MIN --stop-steps $STOP_STEPS --ckpt-every 300 --state-bank /content/runs/bank_smw_train.pkl \\
  > /content/runs/train.log 2>&1
echo "training exited \$? at \$(date -u +%T)" >> /content/runs/train.log
python eval.py --ckpt /content/runs/smw/last.pt --split val --episodes 3 --procs $N --out /content/runs/eval_val.json > /content/runs/eval.log 2>&1
touch /content/runs/ALL_DONE
RUN
setsid nohup bash /content/runs/runner.sh > /content/runs/runner.log 2>&1 < /dev/null &
echo "started training for $MIN minutes: envs=$ENVS steps=$STEPS workers=$N"
sleep 120
tail -n 4 /content/runs/train.log
