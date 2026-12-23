S=root-l4; mkdir -p "$XFER_OUT"; cat > r.sh <<'X'
R=/content/runs/az; L=$R/b/last.pt; for i in $(seq 25); do a=$(( $(date +%s) - $(stat -c %Y $L) )); [ $a -lt 12 ] && break; sleep 8; done; sleep 2; cp $L $R/keep/b-before-x5.pt; md5sum $R/keep/b-before-x5.pt; tail -n 1 $R/b/log.jsonl | cut -c1-120
P=$(pgrep -f "[p]ython3 -u -m rootbot.gpu_exit" | head -1); pkill -f "cloud/[a]z.sh"; kill -TERM $P; t=$SECONDS; while kill -0 $P 2>/dev/null && [ $((SECONDS-t)) -lt 120 ]; do sleep 1; done; echo "handed over after $((SECONDS-t)) s"; kill -0 $P 2>/dev/null && echo STILL THERE; ls -la /dev/shm/ | tail -3; du -sh /dev/shm/root-games* 2>/dev/null
V=$(ls -d /content/x5/rivals/*.bin | paste -sd,); G="--farm gpu --slots 32768 --first 400000 --no-dominance 0.6"; cd /content/x5/az5
(ARGS="$G --rivals $V --rival-share 0.6 --rival-seat 2,1,1,1" SAFE_ARGS="$G" setsid nohup bash cloud/az.sh $R $R/a/last.pt 1797993120 1798086600 >> /content/runs/azjob.txt 2>&1 < /dev/null &)
sleep 150; tail -n 4 $R/run.txt; grep -v "^{" $R/b/run.txt | tail -n 8 | cut -c1-1500; tail -n 3 $R/b/log.jsonl | cut -c1-300; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; pgrep -af "az.sh|dog.sh" | cut -c1-120
X
colab ssh -s $S -- 'cat > /content/r-x5.sh' < r.sh; colab ssh -s $S -- 'bash /content/r-x5.sh' </dev/null; colab ssh -s $S -- 'cat /content/runs/az/keep/b-before-x5.pt' </dev/null > "$XFER_OUT/az-before-x5.pt"; md5sum "$XFER_OUT/az-before-x5.pt"
