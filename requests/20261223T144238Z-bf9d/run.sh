colab sessions; colab usage
for S in root-long1:big root-long2:fix; do echo "== $S"; timeout 60 colab ssh -s ${S%:*} -- "R=/content/runs/${S#*:}; tail -n 2 \$R/run.txt; tail -n 1 \$R/b/log.jsonl | cut -c1-120; ls -la --time-style=full-iso \$R/slim | cut -c30-90; pgrep -af '[t]hen.sh|[b]ig.sh|[r]ootbot.fast' | cut -c1-110; uptime; date -u; free -g | sed -n 2p" </dev/null || echo "NO ANSWER"; done
