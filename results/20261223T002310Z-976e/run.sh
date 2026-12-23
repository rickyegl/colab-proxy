mkdir -p "$OUT"; colab sessions; EA=1797993120; EB=1798043400
run() { S=$1; K=$2; colab ssh -s $S -- 'pkill -f "cloud/[l]ong.sh"; pkill -f "[r]ootbot"; mkdir -p /content/big /content/runs && tar -xz -C /content/big' < "$IN/pay3.tgz"
colab ssh -s $S -- "cat /content/runs/long/duels.txt | sed -E 's#: (tree|policy).*: #: #'; pgrep -af long.sh | head -3; cd /content/big && make -s build/libroot.so 2>&1 | grep -wi error; (FRIENDS=/content/big/start/friends setsid nohup bash cloud/big.sh /content/runs/big $K start/ppo-1.pt $EA $EB 45 > /content/runs/bigjob.txt 2>&1 < /dev/null &); sleep 50; cat /content/runs/big/run.txt; tail -n 1 /content/runs/big/a*/run.txt | cut -c1-220; uptime" </dev/null; }
run root-long1 hybrid; run root-long2 mix; colab usage
