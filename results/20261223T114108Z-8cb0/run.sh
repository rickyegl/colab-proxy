colab sessions; colab usage
for S in root-long1:big root-long2:fix; do echo "== $S"; colab ssh -s ${S%:*} -- "R=/content/runs/${S#*:}; cat \$R/b/total; tail -n 2 \$R/run.txt; tail -n 1 \$R/b/log.jsonl | cut -c1-260; pgrep -af '[b]ig.sh|[r]ootbot.fast' | cut -c1-420; uptime; date -u; ls -la \$R/b \$R/keep" </dev/null; done
