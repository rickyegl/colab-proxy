S=root-fast; colab sessions | tee s.txt; grep -q "\[$S\]" s.txt && { echo exists; exit 3; }
colab new -s $S --gpu L4 || { echo REFUSED; colab sessions; colab usage; exit 4; }
for i in 1 2 3; do colab ssh -s $S -- 'nproc; free -g | sed -n 2p; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; which nvcc clang++' </dev/null && break; sleep 10; done
colab ssh -s $S -- 'mkdir -p /content/az /content/runs && tar -xz -C /content/az' < "$IN/pay.tgz"
colab ssh -s $S -- 'cd /content/az; (setsid nohup bash -c "make -s build/libroot.so build/libgpufarm.so; timeout 200 python3 -m tests.test_gpufarm; timeout 400 python3 -m cloud.gpubench start/exit1.pt --parts --learn --sweep 16384:12:2 --old" > /content/runs/b1.txt 2>&1 < /dev/null &) ; sleep 75; cat /content/runs/b1.txt' </dev/null
colab sessions; colab usage
