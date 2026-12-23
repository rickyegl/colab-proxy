S=root-l4; colab ssh -s $S -- 'mkdir -p /content/az2 && tar -xz -C /content/az2' < "$IN/gf.tgz"
cat > dog.sh <<'X'
# if training writes no log line for 15 minutes, end it: cloud/az.sh then starts it again from its last save
while sleep 60; do f=$(ls -t /content/runs/az/*/log.jsonl | head -1); p=$(pgrep -f "[r]ootbot.gpu_exit" | head -1); [ -n "$p" ] || continue; a=$(( $(date +%s) - $(stat -c %Y $f) )); b=$(ps -o etimes= -p $p | tr -d ' '); [ $a -gt 900 ] && [ "$b" -gt 900 ] && { echo "$(date -u +%T) no sign of life for $a s, ending the program" >> /content/runs/az/run.txt; kill -9 $p; }; done
X
cat > sw2.sh <<'X'
cd /content/az2; make -s build/libroot.so build/libgpufarm.so 2>&1 | grep -wi error; ls build
L=/content/runs/az/b/last.pt; for i in $(seq 25); do a=$(( $(date +%s) - $(stat -c %Y $L) )); [ $a -lt 12 ] && break; sleep 8; done; sleep 2; tail -n 1 /content/runs/az/b/log.jsonl | cut -c1-330
pkill -f "cloud/[a]z.sh"; pkill -f "[r]ootbot.gpu_exit"; sleep 3; cp $L /content/runs/az/keep/b-before-switch.pt; cp $L /content/match/before.pt
(ARGS="--farm gpu --slots 32768 --first 400000" SAFE_ARGS="--groups 2 --fibers 256" setsid nohup bash cloud/az.sh /content/runs/az start/exit-1.pt 1797993120 1798043400 >> /content/runs/azjob.txt 2>&1 < /dev/null &); (setsid nohup bash /content/dog.sh > /dev/null 2>&1 < /dev/null &)
sleep 150; tail -n 3 /content/runs/az/run.txt; tail -n 8 /content/runs/az/b/run.txt | cut -c1-420; nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw --format=csv,noheader; pgrep -af "az.sh|dog.sh|gpu_exit" | cut -c1-140
X
colab ssh -s $S -- 'cat > /content/dog.sh' < dog.sh; colab ssh -s $S -- 'cat > /content/sw2.sh' < sw2.sh; colab ssh -s $S -- 'bash /content/sw2.sh' </dev/null
