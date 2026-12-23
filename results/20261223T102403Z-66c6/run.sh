S=root-l4; colab sessions | tee s.txt; if ! grep -q "root-long2" s.txt || grep -qE "Hardware: L4" s.txt; then echo "LIST NOT READ OR AN L4 IS IN USE: STOPPING HERE"; exit 3; fi
colab new -s $S --gpu L4 2>&1 | tail -5; sleep 5; colab sessions | tee s2.txt; grep -q "^.$S\].*L4" s2.txt || { echo "NO L4 FOR US"; exit 4; }
for i in 1 2 3 4; do colab ssh -s $S -- 'mkdir -p /content/pk && tar -xz -C /content/pk' < "$IN/l4back.tgz" && break; sleep 20; done
cat > r.sh <<'X'
cd /content; nvidia-smi --query-gpu=name,memory.used --format=csv,noheader; [ "$(md5sum < pk/az-release.pt | cut -c1-32)" = c70aa27fda8b828709e7b95728a83916 ] && echo checkpoint ok
for k in az3 az2; do mkdir -p $k; tar xzf pk/$k.tgz -C $k; done
R=/content/runs/az; mkdir -p $R/a $R/b $R/keep $R/slim; cp pk/az-release.pt $R/b/last.pt; cp pk/az-release.pt $R/a/last.pt; touch $R/a/DONE; cp pk/log.jsonl $R/b/log.jsonl; python3 -c "import time;print(75.01+(1798043400-time.time())/60)" > $R/b/total
cat > dog.sh <<'D'
while sleep 60; do f=$(ls -t /content/runs/az/*/log.jsonl | head -1); p=$(pgrep -f "[r]ootbot.gpu_exit" | head -1); [ -n "$p" ] || continue; a=$(( $(date +%s) - $(stat -c %Y $f) )); b=$(ps -o etimes= -p $p | tr -d ' '); [ $a -gt 900 ] && [ "$b" -gt 900 ] && { echo "$(date -u +%T) no sign of life for $a s, ending the program" >> /content/runs/az/run.txt; kill -9 $p; }; done
D
cd az3; make -s build/libroot.so build/libgpufarm.so 2>&1 | grep -wi error; t=$SECONDS; if timeout 300 python3 -m tests.test_gpufarm > /content/test.txt 2>&1; then D=/content/az3; ND="--no-dominance 0.6"; echo "GPU TEST PASSED in $((SECONDS-t)) s"; else D=/content/az2; ND=""; echo "GPU TEST FAILED, using the earlier version without the fix"; cd /content/az2; make -s build/libroot.so build/libgpufarm.so 2>&1 | grep -wi error; fi; tail -n 12 /content/test.txt | cut -c1-500
cd $D; (ARGS="--farm gpu --slots 32768 --first 400000 $ND" SAFE_ARGS="--groups 2 --fibers 256 $ND" setsid nohup bash cloud/az.sh $R $R/a/last.pt 1797993120 1798043400 >> /content/runs/azjob.txt 2>&1 < /dev/null &); (setsid nohup bash /content/dog.sh > /dev/null 2>&1 < /dev/null &)
sleep 100; cat $R/run.txt; tail -n 8 $R/b/run.txt | cut -c1-420; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; pgrep -af "az.sh|dog.sh|gpu_exit" | cut -c1-260
X
colab ssh -s $S -- 'cat > /content/r.sh' < r.sh; colab ssh -s $S -- 'bash /content/r.sh' </dev/null
