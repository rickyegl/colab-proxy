S=root-speed; cat > go.sh <<'X'
cd /content/speed; pkill -f "[r]ootbot.train_"; pkill -f "[r]ootbot.fast_"; sleep 1
[ -d new ] && rm -rf fast && mv new fast; (cd fast && make -s build/libroot.so 2>&1 | grep error; python3 -m tests.test_fast_exit | tail -1); cp out/results.jsonl out/results.before; grep -v -e "exit tuned" -e "league tuned" -e "exit.*|" -e "league.*|" out/results.before > out/results.jsonl
(setsid nohup python3 -u fast/cloud/speed.py --orig base --teachers teach --out out >> job.txt 2>&1 < /dev/null &); sleep 5; wc -l out/results.*; pgrep -af rootbot | cut -c1-140
X
colab ssh -s $S -- 'pgrep -af speed | cut -c1-80; cat > /content/speed/go.sh; bash /content/speed/go.sh' < go.sh
