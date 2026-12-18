#!/usr/bin/env bash
# On the Colab runtime: unpack MarioMax (trainer branch), take the SMW ROM from Drive, install, check, start training.
set -e
ROM="$1"; MIN="${2:-290}"
mkdir -p /content/mariomax /content/roms /content/runs
tar -xzf /content/xfer/mm.tgz -C /content/mariomax
cp "$ROM" /content/roms/smw.sfc
cd /content/mariomax
pip install -q -e snes/super-mario-world -e suite 2>&1 | grep -vi notice || true
export SMW_ROM=/content/roms/smw.sfc MARIOMAX_CACHE=/content/mmcache
echo "cpus: $(nproc)"; free -g | head -2; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch; print('torch', torch.__version__, torch.cuda.is_available())"
python -c "import mariomax_suite as s; e=s.make_env('smw', obs_type='gray84'); e.close(); print('env ok')"
cd train
setsid nohup env SMW_ROM=$SMW_ROM MARIOMAX_CACHE=$MARIOMAX_CACHE python train.py --out /content/runs/smw-l4 --total 1e9 --minutes "$MIN" > /content/runs/train.log 2>&1 < /dev/null &
echo "started training for $MIN minutes"
sleep 240
tail -n 6 /content/runs/train.log
