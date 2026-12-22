set -e
S=root-cpu1; colab sessions
colab new -s $S --high-mem
ssh_() { colab ssh -s $S -- "$1"; }
for i in 1 2 3 4; do ssh_ 'nproc; free -g | sed -n 2p; grep -m1 "model name" /proc/cpuinfo' </dev/null && break; sleep 15; done
colab ssh -s $S -- 'mkdir -p /content/root && tar -xz -C /content/root' < "$IN/code.tgz"
ssh_ 'cd /content/root && python3 -c "import torch,numpy;print(torch.__version__)" && grep -o -m1 avx512f /proc/cpuinfo | head -1; make -s build/libroot.so build/bench && build/bench 3 $(nproc) 1 | tail -3; mkdir -p /content/runs; (setsid nohup bash cloud/exit.sh /content/runs/root-cpu1 128 0 400 40 1440 > /content/runs/job.txt 2>&1 < /dev/null &) ; sleep 100; tail -n 3 /content/runs/root-cpu1/run.txt /content/runs/job.txt; free -g | sed -n 2p' </dev/null
colab usage
