colab sessions | tee s.txt; if [ "$(grep -c '^\[root' s.txt)" -gt 0 ]; then echo "a machine is already up, not starting"; exit 3; fi
for k in 1 2; do S=root-long$k; colab new -s $S --high-mem || exit 4
for i in 1 2 3 4; do colab ssh -s $S -- 'nproc; free -g | sed -n 2p; grep -m1 "model name" /proc/cpuinfo' </dev/null && break; sleep 15; done
colab ssh -s $S -- 'mkdir -p /content/root /content/runs && tar -xz -C /content/root' < "$IN/pay.tgz"
colab ssh -s $S -- "cd /content/root && make -s build/libroot.so 2>&1 | grep -i error; (setsid nohup bash cloud/long.sh /content/runs/long /content/root/start 44 $k > /content/runs/job.txt 2>&1 < /dev/null &); sleep 45; cat /content/runs/job.txt; tail -n 2 /content/runs/long/run.txt | cut -c1-220; uptime" </dev/null; done
colab usage; colab sessions
