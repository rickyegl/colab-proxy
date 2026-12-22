colab ssh -s root-cpu1 -- 'mkdir -p /content/fix; cat > /content/fix/fast_rl.py' < fast_rl.py
colab ssh -s root-cpu1 -- 'cat > /content/fix/round1.sh' < round1.sh
colab ssh -s root-cpu1 -- 'cat > /content/fix/fix.sh' < fix.sh
colab ssh -s root-cpu1 -- 'setsid nohup bash /content/fix/fix.sh > /content/fix/out 2>&1 < /dev/null & sleep 1; pgrep -af "round1.sh|chain|rootbot" | cut -c1-130; tail -n 3 /content/runs/r2/exam.txt | cut -c1-160' </dev/null
