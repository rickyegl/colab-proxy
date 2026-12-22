#!/bin/bash
# stop this project's old job on this runtime and start round one, seed $1
pkill -f 'cloud/round1.sh /content/runs/r1'; pkill -f 'rootbot[.]'; sleep 2
cd /content/root; make -s build/libroot.so 2>&1 | grep -i error; mkdir -p /content/runs/r2
setsid nohup bash cloud/round1.sh /content/runs/r2 $1 > /content/runs/job.txt 2>&1 < /dev/null &
sleep 45; tail -n 2 /content/runs/r2/run.txt; cat /content/runs/job.txt; pgrep -af 'python3 -u' | cut -c1-150; uptime
