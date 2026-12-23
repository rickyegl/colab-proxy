S=root-long2; colab ssh -s $S -- 'mkdir -p /content/fix && tar -xz -C /content/fix' < "$IN/payf.tgz"
cat > r.sh <<'X'
tail -n 2 /content/runs/big/b/run.txt | cut -c1-120; cp /content/runs/big/b/last.pt /content/runs/big/keep/b-stopped.pt; mkdir -p "/content/out"
pkill -f "cloud/[b]ig.sh"; pkill -f "[r]ootbot"; sleep 1; R=/content/runs/fix; mkdir -p $R/a0; cp /content/fix/start/fix0.pt $R/a0-player.pt; touch $R/a0/DONE; date +%s > $R/mid
cd /content/fix; make -s build/libroot.so 2>&1 | grep -wi error; (EXTRA="--no-dominance 0.6" SEED=61 setsid nohup bash cloud/big.sh $R hybrid start/fix0.pt 1798009200 1798043400 1 > /content/runs/fixjob.txt 2>&1 < /dev/null &)
sleep 60; cat $R/run.txt; tail -n 2 $R/a/run.txt | cut -c1-250; pgrep -af "rootbot" | cut -c1-400
X
colab ssh -s $S -- 'cat > /content/r.sh' < r.sh; colab ssh -s $S -- 'bash /content/r.sh' </dev/null; mkdir -p "$XFER_OUT"; colab ssh -s $S -- 'cat /content/runs/big/keep/b-stopped.pt' </dev/null > "$XFER_OUT/ppo-stopped.pt"; ls -la "$XFER_OUT"
