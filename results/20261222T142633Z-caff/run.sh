set -u
IN=${IN:-$PWD}
W=$(mktemp -d); git clone -q --no-checkout --depth 1 "$(git -C "$IN" remote get-url origin)" "$W/g" 2>/dev/null
# the token header lives in the checkout's local config, so push from the checkout itself
for i in 1 2; do colab ssh -s root-cpu$i -- 'cd /content/runs && tar -cz r1 | base64 -w0; echo; echo END' </dev/null | awk '/^H4sI/' | base64 -d > "$W/seed$i.tgz"; tar tzf "$W/seed$i.tgz" | wc -l; ls -l "$W/seed$i.tgz"; done
colab ssh -s root-cpu2 -- 'pkill -f "[c]loud/round1.sh /content/runs/r2 2"; pkill -f "[r]ootbot.fast_"; pkill -f "[r]ootbot.match"; sleep 1; rm -f /content/runs/r2/*/last.tmp; cd /content/runs && tar -cz r2 | base64 -w0; echo' </dev/null | awk '/^H4sI/' | base64 -d > "$W/r2seed2.tgz"; tar tzf "$W/r2seed2.tgz" | head -20
colab ssh -s root-cpu1 -- 'mkdir -p /content/x && tar -xz -C /content/x && [ ! -e /content/runs/r2b ] && mv /content/x/r2 /content/runs/r2b; ls /content/runs/r2b' < "$W/r2seed2.tgz"
colab ssh -s root-cpu1 -- 'cat > /content/chain.sh' < "$IN/chain.sh"
colab ssh -s root-cpu1 -- 'setsid nohup bash /content/chain.sh > /content/runs/job2.txt 2>&1 < /dev/null & sleep 2; pgrep -af chain.sh; tail -n 2 /content/runs/r2/exam.txt | cut -c1-200' </dev/null
cd "$(git -C "$IN" rev-parse --show-toplevel)"; git config user.name x; git config user.email x@users.noreply.github.com
B=$(echo "Root-Bot, first round on the original training code, stopped at 14:18 UTC: seed1.tgz and seed2.tgz hold r1/ (nets, snapshots, resumable last.pt, logs, exams)" | git hash-object -w --stdin)
A=$(git hash-object -w "$W/seed1.tgz"); C=$(git hash-object -w "$W/seed2.tgz")
T=$(printf '100644 blob %s\tREADME.txt\n100644 blob %s\tseed1.tgz\n100644 blob %s\tseed2.tgz\n' $B $A $C | git mktree)
K=$(git commit-tree $T -m "Root-Bot: the original-code first round, both seeds"); git push -q origin $K:refs/heads/progress/root-r1 && echo pushed $K
