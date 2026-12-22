S=root-speed; cat > go.sh <<'X'
cd /content/speed; pkill -f "cloud/[s]peed.py"; sleep 1; pkill -f "[r]ootbot.fast_"; sleep 1; rm -f out/FINISHED; tail -n 2 out/results.jsonl
(setsid nohup python3 -u fast/cloud/speed.py --orig base --teachers teach --out out --algos league --seeds 6 --fractions 25 --long-seeds 0 >> job.txt 2>&1 < /dev/null &); sleep 5; wc -l out/results.jsonl; pgrep -af rootbot | cut -c1-140
X
colab ssh -s $S -- 'cat > /content/speed/go.sh; bash /content/speed/go.sh' < go.sh
