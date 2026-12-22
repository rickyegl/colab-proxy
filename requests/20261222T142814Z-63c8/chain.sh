#!/bin/bash
# on root-cpu1: when seed 1 is finished, run seed 2 in its own folder
cd /content/root
until [ -f /content/runs/r2/DONE ]; do sleep 20; pgrep -f 'cloud/round1.sh /content/runs/r2 1' >/dev/null || { [ -f /content/runs/r2/DONE ] || { echo "seed 1 stopped early"; bash cloud/round1.sh /content/runs/r2 1; }; }; done
bash cloud/round1.sh /content/runs/r2b 2
