#!/bin/bash
# on root-cpu1: at the start of the next training session, swap in the fixed league code and let the round go on; the league then catches up
cd /content/root; mkdir -p /content/fix
for i in $(seq 900); do p=$(pgrep -f "python3 -u -m rootbot.fast_" | head -1); if [ -n "$p" ]; then e=$(ps -o etimes= -p $p | tr -d ' '); [ -n "$e" ] && [ "$e" -le 5 ] && break; fi; sleep 0.5; done
R=/content/runs/r2; b=$(pgrep -f "^bash cloud/round1.sh $R 1"); kill $b; kill $p; sleep 1
cp /content/fix/fast_rl.py rootbot/fast_rl.py; cp /content/fix/round1.sh cloud/round1.sh
for f in $R/nets/league-*.bin; do [ "$f" != $R/nets/league-5.bin ] && cmp -s "$f" $R/nets/league-5.bin && mv "$f" "$f.stale"; done
echo "NOTE: league exams at 10 minutes or more above this line are of its 5-minute network (its restart had failed); they are repeated below" >> $R/exam.txt; date >> /content/fix/log; ls $R/nets >> /content/fix/log
