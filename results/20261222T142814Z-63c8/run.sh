colab ssh -s root-cpu1 -- 'cat > /content/chain.sh' < chain.sh
colab ssh -s root-cpu1 -- 'setsid nohup bash /content/chain.sh > /content/runs/job2.txt 2>&1 < /dev/null & sleep 25; pgrep -af chain.sh; cat /content/runs/job2.txt; ls /content/runs/r2b/nets; tail -n 1 /content/runs/r2/run.txt | cut -c1-200; pgrep -af "round1.sh"' </dev/null
colab ssh -s root-cpu2 -- 'pgrep -af "rootbot|round1" | grep -v pgrep; uptime' </dev/null
colab stop -s root-cpu2; sleep 3; colab sessions; colab usage
