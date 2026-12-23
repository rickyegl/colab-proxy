cat > r.sh <<'X'
pgrep -f "^bash /content/nx/after.sh" && { echo already there; exit 1; }; [ "$(tail -n 1 /content/runs/big/run.txt | grep -c "b: .* minutes to go")" = 1 ] || { echo "stage b not running, nothing done"; exit 1; }
(setsid nohup bash /content/nx/after.sh > /content/runs/after.txt 2>&1 < /dev/null &); sleep 3; ls /content/nx /content/runs/big | tr "\n" " "; echo; pgrep -af "after.sh|big.sh|rootbot.fast" | cut -c1-110; tail -n 1 /content/runs/big/b/log.jsonl | cut -c1-90; cat /content/runs/after.txt; cat /content/runs/big/b/total
X
colab ssh -s root-long1 -- 'cat > /content/r-nx.sh' < r.sh; colab ssh -s root-long1 -- 'bash /content/r-nx.sh' </dev/null
