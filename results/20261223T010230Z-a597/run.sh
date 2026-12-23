S=root-long1; colab ssh -s $S -- 'cat > /content/big/start/tuned2.pt' < tuned2.pt
cat > r.sh <<'X'
pkill -f "cloud/[b]ig.sh"; pkill -f "[r]ootbot"; sleep 1; cd /content/runs && mv big big-first && mkdir -p big/a0 && cp /content/big/start/tuned2.pt big/a0-player.pt && touch big/a0/DONE && echo $(date +%s) > big/mid
cd /content/big; setsid nohup bash cloud/big.sh /content/runs/big hybrid start/ppo-1.pt 1797993120 1798043400 45 > /content/runs/bigjob.txt 2>&1 < /dev/null &
sleep 75; cat /content/runs/big/run.txt; grep -v '^{' /content/runs/big/a/run.txt; tail -n 2 /content/runs/big/a/run.txt | cut -c1-250; ls /content/runs/big; pgrep -af "big.sh|rootbot" | cut -c1-120
X
colab ssh -s $S -- 'cat > /content/r.sh' < r.sh; colab ssh -s $S -- 'bash /content/r.sh' </dev/null
