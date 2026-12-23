colab sessions
for S in root-long1:big root-long2:fix; do echo "== $S"; colab ssh -s ${S%:*} -- "R=/content/runs/${S#*:}; tail -n 3 \$R/run.txt; tail -n 1 \$(ls -t \$R/*/log.jsonl | head -1) | cut -c1-230; pgrep -af '[r]ootbot.fast' | cut -c1-130; df -h /content | tail -1" </dev/null; done
