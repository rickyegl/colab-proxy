colab ssh -s root-long2 -- 'mkdir -p /content/pq && tar -xz -C /content/pq' < "$IN/pq.tgz"
cat > r.sh <<'X'
[ -f /content/runs/fix/b/DONE ] && { echo "stage b already over, nothing changed"; exit 1; }
cp /content/pq/b-player.pt /content/runs/fix/b-player.pt; pkill -f "cloud/[t]hen.sh /content/runs/fix"; sleep 1; cd /content/ext; V=$(ls -d /content/pq/rivals/*.bin | paste -sd,)
(EXTRA="--no-dominance 0.6 --rivals $V --rival-share 0.6 --rival-seat 2,1,1,1" SEED=91 END_C=1798086600 setsid nohup bash cloud/then.sh /content/runs/fix hybrid start/fix0.pt 1798009200 1798043400 1 > /content/runs/extjob.txt 2>&1 < /dev/null &)
sleep 3; pgrep -af "[t]hen.sh|[b]ig.sh|[r]ootbot.fast" | cut -c1-140; tr '\0' '\n' < /proc/$(pgrep -f "^bash cloud/then.sh" | head -1)/environ | grep "^EXTRA\|END_C\|SEED" | cut -c1-400; tail -n 1 /content/runs/fix/b/log.jsonl | cut -c1-90
X
colab ssh -s root-long2 -- 'cat > /content/r-pq.sh' < r.sh; colab ssh -s root-long2 -- 'bash /content/r-pq.sh' </dev/null
