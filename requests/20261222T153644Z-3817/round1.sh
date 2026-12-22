#!/usr/bin/env bash
# Round one: rank the contenders cheaply. Every contender gets the same minutes on the same machine, the same network size and the same
# teacher as its start, with an exam against fixed opponents after each session. "hybrid" is PPO for the first half and expert iteration
# after. HALF is the last whole session before the middle. Run it on two machines with different seeds to see how much is luck. Resumable.
# Usage: cloud/round1.sh RUN_DIR SEED [H L TEACH_MIN MIN_EACH SESSION_MIN TABLES THINK_MS]
set -uo pipefail
cd "$(dirname "$0")/.."; R=$1; SEED=$2; H=${3:-128}; L=${4:-0}; TM=${5:-5}; TOT=${6:-30}; SES=${7:-5}; TAB=${8:-600}; MS=${9:-5}; G=${GAMES:-1000}; HALF=$((TOT/2/SES*SES)); mkdir -p "$R"/{teacher,nets}; make build/libroot.so || exit 1
. cloud/lib.sh
fails=0; bad() { fails=$((fails+1)); echo "stopped early, try $fails" >> "$R/run.txt"; [ $fails -gt 5 ] && exit 1; sleep 10; }
rl() { python3 -u -m rootbot.fast_rl --algo $1 --out "$R/$1" --init "$R/teacher/last.pt" --seed $SEED --H $H --L $L --minutes $SES --total-minutes $TOT --lr 3e-4 --lr-end 1e-4 >> "$R/run.txt" 2>&1; }
ex() { python3 -u -m rootbot.fast_exit --out "$R/$1" --init "$2" --seed $SEED --H $H --L $L --sims 200 --minutes $SES --total-minutes $3 --lr 5e-4 --lr-end 1e-4 --reuse 3 --buffer 1500000 --keep 300000 >> "$R/run.txt" 2>&1; }
exams() { echo "$1 | $(tail -n 3 "$R/run.txt" | grep "^done" | tail -n 1)" >> "$R/exam.txt"; exam "$1 | no search vs hand-written search" "policy:$2:0.3" mcts:400 $G; exam "$1 | search vs hand-written search" "tree:$2:400:0.3:1:1" mcts:400 $G; exam "$1 | no search vs teacher with search" "policy:$2:0.3" "tree:$R/nets/teacher.bin:200:0.3:1:1" $G; }
until [ -f "$R/nets/teacher.bin" ]; do
  python3 -u -m rootbot.fast_exit --out "$R/teacher" --teach 1 --seed $SEED --H $H --L $L --lr 1e-3 --lr-end 2e-4 --reuse 4 --buffer 1500000 --keep 1000 --minutes $TM --total-minutes $TM >> "$R/run.txt" 2>&1 && cp "$R/teacher/net.bin" "$R/nets/teacher.bin" && exams "teacher 0 min" "$R/nets/teacher.bin" || bad
done
for ((k=1; k*SES<=TOT; k++)); do t=$((k*SES))
  for a in ppo mirror league exit hybrid; do n="$R/nets/$a-$t.bin"; [ -f "$n" ] && continue
    if [ $a = hybrid ]; then [ $t -le $HALF ] && continue; [ -f "$R/ppo-half.pt" ] || continue; until ex hybrid "$R/ppo-half.pt" $HALF; do bad; done
    elif [ $a = exit ]; then until ex exit "$R/teacher/last.pt" $TOT; do bad; done
    else until rl $a; do bad; done; fi
    [ -f "$R/$a/net.bin" ] || continue; cp "$R/$a/net.bin" "$n"; [ $a = ppo ] && [ $t = $HALF ] && cp "$R/ppo/last.pt" "$R/ppo-half.pt"; exams "$a $t min" "$n"
  done
done
args=(); for a in ppo mirror league exit hybrid; do [ -f "$R/nets/$a-$TOT.bin" ] && args+=(--net "$a=$R/nets/$a-$TOT.bin"); [ $a != hybrid ] && [ -f "$R/nets/$a-$HALF.bin" ] && args+=(--net "$a at half time=$R/nets/$a-$HALF.bin"); done
python3 -u -m rootbot.final --out "$R/table" "${args[@]}" --net "teacher=$R/nets/teacher.bin" --think-ms $MS --tables $TAB > "$R/table.txt" 2>&1
# outside opponents, never trained on: Clockwork at default difficulty and RootAI's method
for a in teacher ppo mirror league exit hybrid; do n="$R/nets/$a-$TOT.bin"; [ $a = teacher ] && n="$R/nets/teacher.bin"; [ -f "$n" ] || continue
  exam "$a | OUTSIDE search 400 vs Clockwork" "tree:$n:400:0.3:1:1" clockwork $G; exam "$a | OUTSIDE search 3200 vs Clockwork" "tree:$n:3200:0.3:1:1" clockwork $((G/2)); exam "$a | OUTSIDE search 400 vs RootAI method" "tree:$n:400:0.3:1:1" rootai:200:100:r $((G/2)); done
touch "$R/DONE"
