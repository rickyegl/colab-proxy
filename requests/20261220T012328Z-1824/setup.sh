#!/usr/bin/env bash
# On the Colab runtime: unpack MarioMax (trainer branch), take the SMW ROM, install, check,
# build the start-state bank, start training in the background.
set -e
ROM="$1"; MIN="${2:-290}"; STOP_STEPS="${3:-0}"
mkdir -p /content/mariomax /content/roms /content/runs
tar -xzf /content/xfer/mm.tgz -C /content/mariomax
cp "$ROM" /content/roms/smw.sfc
cd /content/mariomax
pip install -q -e snes/super-mario-world -e suite 2>&1 | grep -vi notice || true
export SMW_ROM=/content/roms/smw.sfc MARIOMAX_CACHE=/content/mmcache
echo "cpus: $(nproc)"; free -g | head -2; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch; print('torch', torch.__version__, torch.cuda.is_available())"
python -c "import mariomax_suite as s; e=s.make_env('smw', obs_type='features'); e.close(); print('env ok')"
if [ -f /content/xfer/resume.tgz ]; then mkdir -p /content/runs/smw-l4 && tar -xzf /content/xfer/resume.tgz -C /content/runs/smw-l4 && echo "resuming from backup: $(ls /content/runs/smw-l4)"; fi
cd train
# Starting points inside every training level (about half a minute), kept with the run.
[ -f /content/runs/bank_smw_train.pkl ] || python build_state_bank.py --out /content/runs/bank_smw_train.pkl --procs "$(nproc)" | tail -n 1
setsid nohup env SMW_ROM=$SMW_ROM MARIOMAX_CACHE=$MARIOMAX_CACHE python train.py --out /content/runs/smw-l4 \
  --envs $(( $(nproc) * 4 )) --workers "$(nproc)" --steps 64 --minibatches 8 --no-amp --total 1e9 --minutes "$MIN" --stop-steps "$STOP_STEPS" --ckpt-every 300 \
  --state-bank /content/runs/bank_smw_train.pkl > /content/runs/train.log 2>&1 < /dev/null &
echo "started training for $MIN minutes"
sleep 90
tail -n 6 /content/runs/train.log
