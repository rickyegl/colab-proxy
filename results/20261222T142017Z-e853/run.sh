S=root-speed; colab sessions | tee s.txt; n=$(grep -c '^\[' s.txt); if grep -q '^\[colab\] No active' s.txt; then n=0; fi
if [ "$n" -gt 3 ]; then echo "already $n machines, not starting"; exit 3; fi
colab new -s $S --high-mem || exit 4
ssh_() { colab ssh -s $S -- "$1"; }
for i in 1 2 3 4; do ssh_ 'nproc; free -g | sed -n 2p; grep -m1 "model name" /proc/cpuinfo' </dev/null && break; sleep 15; done
colab ssh -s $S -- 'mkdir -p /content/speed && tar -xz -C /content/speed' < "$IN/pay.tgz"
ssh_ 'cd /content/speed && python3 -c "import torch;print(torch.__version__)" && (setsid nohup bash runner.sh > runner.txt 2>&1 < /dev/null &); sleep 60; cat progress.log runner.txt; tail -n 2 out/*.txt | cut -c1-300' </dev/null
colab sessions; colab usage
