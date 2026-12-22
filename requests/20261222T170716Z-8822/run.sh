S=root-speed; colab sessions | tee s.txt; n=$(grep -c '^\[root' s.txt)
if [ "$n" -gt 1 ] || [ "$(grep -c '^\[' s.txt)" -gt 1 ]; then echo "already more than one machine, not starting"; exit 3; fi
colab new -s $S --high-mem || exit 4
ssh_() { colab ssh -s $S -- "$1"; }
for i in 1 2 3 4; do ssh_ 'nproc; free -g | sed -n 2p; grep -m1 "model name" /proc/cpuinfo' </dev/null && break; sleep 15; done
colab ssh -s $S -- 'mkdir -p /content/speed && tar -xz -C /content/speed' < "$IN/pay2.tgz"
ssh_ 'cd /content/speed && (cd base && make -s build/libroot.so 2>&1 | grep error; cd ../fast && make -s build/libroot.so build/test_fast 2>&1 | grep error; build/test_fast && python3 -m tests.test_fast_rl && python3 -m tests.test_fast_exit); (setsid nohup python3 -u fast/cloud/speed.py --orig base --teachers teach --out out > job.txt 2>&1 < /dev/null &); sleep 45; cat job.txt; ls out; uptime' </dev/null
colab sessions; colab usage
