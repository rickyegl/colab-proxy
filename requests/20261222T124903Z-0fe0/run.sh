set -e
S=root-cpu2
colab ssh -s $S -- 'tar -xz -C /content/root' < "$IN/code.tgz"
colab ssh -s $S -- "cd /content/root; pkill -f 'cloud/[e]xit.sh'; pkill -f 'rootbot.train_[e]xit'; sleep 2; make -s build/libroot.so; tail -n 1 /content/runs/root-cpu2/run.txt; (setsid nohup bash cloud/rl.sh /content/runs/root-cpu2 256 1 \"ppo league mirror\" 20 480 60 > /content/runs/job.txt 2>&1 < /dev/null &) ; sleep 240; tail -n 3 /content/runs/root-cpu2/run.txt; cat /content/runs/job.txt; pgrep -af rootbot; uptime" </dev/null
cd "$(git rev-parse --show-toplevel)" && git fetch -q --depth=1 origin main && bin/watch.sh
